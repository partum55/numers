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


TEXT = np.array(["Hello World", "  ab\tc  ", "ΌΣΟΣ σ", "ǆa ßx", "aaa", "", "x1²٣", "Ab Cd", "ŉ ﬁ", "-12"])
RAW = np.array([b"Hello World", b"  ab\tc  ", b"aaa", b"", b"x1", b"Ab Cd", b"-12", b"\xffz"])


def strings_outcome(xp, code):
    names = {"xp": xp, "s": xp.strings, "c": xp.char, "t": xp.asarray(TEXT), "b": xp.asarray(RAW)}
    try:
        r = eval(code, names)
    except Exception as e:
        return e
    return [np.asarray(x) for x in (r if isinstance(r, tuple) else (r,))]


@pytest.mark.parametrize("code", [
    *[f"s.{f}(t)" for f in ["isalpha", "isdigit", "isdecimal", "isnumeric", "isspace", "isalnum", "islower", "isupper",
                            "istitle", "str_len", "upper", "lower", "swapcase", "capitalize", "title", "strip",
                            "lstrip", "rstrip", "expandtabs", "encode"]],
    *[f"s.{f}(b)" for f in ["isalpha", "isdigit", "isspace", "isalnum", "islower", "isupper", "istitle", "str_len",
                            "upper", "lower", "swapcase", "capitalize", "title", "strip", "lstrip", "rstrip",
                            "expandtabs", "isdecimal", "isnumeric"]],
    "s.find(t, 'a')", "s.rfind(t, 'a')", "s.find(t, 'a', 1, -1)", "s.count(t, 'a')", "s.count(t, '')", "s.count(t, 'a', -3)",
    "s.find(t, '', 20)", "s.rfind(t, '', 2, 4)", "s.index(t[4:5], 'a')", "s.index(t, 'a')", "s.rindex(t[4:5], 'a', 0, 2)",
    "s.startswith(t, 'a')", "s.startswith(t, '', 11)", "s.endswith(t, ' ')", "s.endswith(t, 'a', 0, 2)",
    "s.startswith(t, xp.asarray(['H', ' ']).reshape(2, 1))", "s.find(b, b'a')", "s.count(b, b'a', 1)", "s.find(b, 'a')",
    "s.find(t, 'a', 1.5)", "s.strip(t, 'aΣ ')", "s.lstrip(b, b' a')", "s.rstrip(t, xp.asarray(['dl', 'c ']).reshape(2, 1))",
    "s.replace(t, 'a', 'XY')", "s.replace(t, 'a', '', 1)", "s.replace(t, '', '-')", "s.replace(t, '', '-', 2)",
    "s.replace(b, b'a', b'bb')", "s.replace(t, 'l', xp.asarray(['1', '22']).reshape(2, 1), xp.asarray([0, -1, 1]).reshape(3, 1, 1))",
    "s.center(t, 13)", "s.center(t, 4, '*')", "s.ljust(t, 12, '.')", "s.rjust(t, xp.arange(10))", "s.center(b, 9, b'-')",
    "s.center(t, 5, '**')", "s.center(t, 5.0)", "s.zfill(t, 6)", "s.zfill(b, 4)", "s.zfill(xp.asarray(['+1', '-', '+', 'x-']), 3)",
    "s.partition(t, 'a')", "s.rpartition(t, 'a')", "s.partition(b, b' ')", "s.partition(t, '')",
    "s.multiply(t, 3)", "s.multiply(t, xp.arange(-1, 9))", "s.multiply(b, 2)", "s.multiply(t, 2.0)",
    "s.expandtabs(xp.asarray(['a\\tbc\\td\\ne\\tf', '\\t\\r\\tx']), 4)", "s.expandtabs(t, 0)",
    "s.slice(t, 2)", "s.slice(t, 1, None)", "s.slice(t, None, None, -1)", "s.slice(t, -2, 1, -1)", "s.slice(t, 1, 8, 3)",
    "s.slice(b, xp.arange(8), None, 2)", "s.slice(t, 0, 3, 0)",
    "s.encode(t, 'ascii', 'ignore')", "s.encode(t, 'latin-1', 'replace')", "s.encode(t, 'ascii')", "s.encode(t[:2], 'ascii')",
    "s.decode(b[:-1])", "s.decode(b)", "s.decode(b, 'utf-8', 'replace')", "s.decode(b, 'utf8', 'ignore')", "s.decode(b, 'latin-1')",
    "s.decode(xp.asarray([b'\\xc3']))", "s.decode(xp.asarray([b'a\\xc3(']))", "s.decode(b, 'ascii', 'replace')",
    "s.translate(t, str.maketrans({'a': 'xyz', 'l': None, 'o': 'O'}))", "s.translate(b, bytes.maketrans(b'a', b'z'), b'l')",
    "s.translate(b, None, b' ')",
    "s.mod(xp.asarray(['%d-', '%5.2f', '%-6s|', '%x', '%+05d', '%#o', '%e', '%g', '%G', '%c']), 42)",
    "s.mod(xp.asarray(['%s', '%.3s', '%5s|']), xp.asarray(['abcdef', 'xyz', 'q']))", "s.mod(xp.asarray(['%s', '%-6s|', '%.2s']), xp.asarray([1.5, 0.1, 1e300]))",
    "s.mod(xp.asarray(['%.3e|%10.4g|%-8.2f|%#.0f|%g|%g']), 1234.5678)", "s.mod(xp.asarray(['%g %%']), xp.asarray([1e-5, 1e16, 0.0001, 123456789.0, -0.0]))",
    "s.mod(xp.asarray(['%f', '%E', '%d']), float('inf'))[:2]", "s.mod(xp.asarray(['%d']), xp.asarray([2.9, -2.9]))",
    "s.mod(xp.asarray(['%x']), 2.5)", "s.mod(xp.asarray(['%d']), 'a')", "s.mod(xp.asarray(['%d %d']), 1)", "s.mod(xp.asarray(['ab']), 1)",
    "s.mod(xp.asarray([b'%d|%s']), 5)", "s.mod(xp.asarray([b'%s']), xp.asarray([b'xy']))", "s.mod(xp.asarray(['%s']), True)",
    "s.add(t, t)", "s.equal(t, t[::-1])", "s.less(t, 'b')", "s.greater_equal(b, b'a')", "s.not_equal(t, b)",
    "s.upper('ab')", "s.str_len(['a', 'bcd'])", "s.upper(xp.arange(3))", "s.str_len(xp.arange(3))", "s.find(t, b'a')",
    "c.equal(xp.asarray(['a ', 'b']), xp.asarray(['a', 'b  ']))", "c.less(xp.asarray(['a ', 'b']), 'b')",
    "c.compare_chararrays(xp.asarray(['a ', 'b']), xp.asarray(['a', 'c']), '<', True)",
    "c.compare_chararrays(t, t, b'!=', False)", "c.compare_chararrays(t, t, 'x', False)",
    "c.multiply(t, 2)", "c.multiply(t, 2.5)", "c.partition(t, 'a')", "c.rpartition(b, b'a')", "c.join('-', t)",
    "c.join(xp.asarray([':', '-']).reshape(2, 1), t)", "c.array(['abc', 'd'], itemsize=2)", "c.array([b'abc'], unicode=True)",
    "c.array('abc')", "c.array([1, 22])", "c.asarray(['a', 'bb'])", "c.upper(t)", "c.str_len(b)", "c.chararray((2, 3), 4).shape",
    "c.chararray((2,), 2, True, buffer=b'a\\0\\0\\0b\\0\\0\\0c\\0\\0\\0d\\0\\0\\0')",
    "t == 1", "t != 1", "t == b", "t != b", "t < b", "b == 1.5", "xp.argmax(t)", "xp.argmin(b)", "xp.argmax(t.reshape(2, 5), axis=1)",
    "xp.max(t)", "xp.maximum(t, t)", "t * 2", "xp.ptp(t)",
])
def test_strings_as_numpy(code):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        ours, theirs = strings_outcome(nr, code), strings_outcome(np, code)
    if isinstance(theirs, Exception):
        assert isinstance(ours, Exception), (ours, theirs)
        if not isinstance(ours, NotImplementedError):
            base = TypeError if isinstance(theirs, TypeError) else ValueError if isinstance(theirs, ValueError) else type(theirs)
            assert isinstance(ours, base), (ours, theirs)
        return
    assert not isinstance(ours, Exception), ours
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs):
        assert (a.dtype, a.shape) == (b.dtype, b.shape), (a, b)
        np.testing.assert_array_equal(a, b)


def test_namespaces_match_numpy():
    names = {n for n in dir(np.strings) if not n.startswith("_")}
    assert names <= set(dir(nr.strings))
    legacy_internals = {"array_function_dispatch", "asnarray", "functools", "narray", "ndarray", "np", "overrides",
                        "set_module", "strings_multiply", "strings_partition", "strings_rpartition"}
    names = {n for n in dir(np.char) if not n.startswith("_")} - legacy_internals
    assert names <= set(dir(nr.char)), names - set(dir(nr.char))


def test_char_split_needs_object_arrays():
    with pytest.raises(NotImplementedError, match="object arrays"):
        nr.char.split(nr.array(["a b"]))


@pytest.mark.parametrize("code", [
    "s.center(b, 9, '*')", "s.center(t, 9, b'*')", "s.replace(b, 'a', 'XY')", "s.replace(b, 'l', b'L')",
    "s.partition(b, ' ')", "s.rpartition(t, b'a')", "s.find(b, 'a')", "s.startswith(t, b'a')",
    "xp.multiply(t, 3, out=xp.zeros(10, 'U4'))", "xp.multiply(b, 2, out=xp.zeros(8, 'S3'))", "xp.multiply(t, 2)",
    "xp.equal(t, b)", "xp.less(b, t)",
])
def test_mixed_kinds_as_numpy(code):
    test_strings_as_numpy(code)


def test_inplace_multiply_cuts_to_width():
    a = nr.array(["a", "bc"])
    a *= 3
    assert a.tolist() == ["aa", "bc"]


def test_multiply_into_out_does_not_build_the_whole_repeat():
    a = nr.array(["ab"] * 4)
    nr.multiply(a, 10**12, out=a)
    assert a.tolist() == ["ab"] * 4


@pytest.mark.parametrize("code", [
    "xp.multiply(3, xp.asarray(['ab']), out=xp.empty(1, 'U6'))", "xp.multiply(2, xp.asarray([b'ab', b'c']), out=xp.empty(2, 'S3'))",
    "xp.asarray(['\u0661\u0662', '\uff17']).astype(int)", "xp.asarray(['2020-01-01']).astype('M8[D]')",
    "xp.asarray(['2020-01-01', '2020-01-01T10']).astype('M8')", "xp.asarray(['1', 'NaT']).astype('m8[s]')",
    "xp.asarray(['a', 'b']) == None", "xp.asarray(['a']) != object()", "xp.asarray([['a'], ['b']]) == None",
])
def test_review_fixes_as_numpy(code):
    test_strings_as_numpy(code)


@pytest.mark.parametrize("code, error", [
    ("xp.asarray(['300']).astype('u1')", OverflowError), ("xp.asarray(['-1']).astype('u1')", OverflowError),
    ("xp.asarray(['-129']).astype('i1')", OverflowError),
    ("xp.strings.decode(xp.asarray([b'\\xff']))", UnicodeDecodeError),
    ("xp.strings.encode(xp.asarray(['\u00df']), 'ascii')", UnicodeEncodeError),
    ("xp.asarray(['\u00e9']).astype('S')", UnicodeEncodeError), ("xp.asarray([b'\\xff']).astype('U')", UnicodeDecodeError),
    ("xp.strings.center(xp.asarray([b'a']), 3, '\u00e9')", UnicodeEncodeError),
    ("xp.char.array(['\u00e9'], unicode=False)", UnicodeEncodeError),
])
def test_error_types_as_numpy(code, error):
    for xp in (np, nr):
        with pytest.raises(error):
            eval(code, {"xp": xp})
