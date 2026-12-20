"""roll, fftshift, tile, repeat, byteswap, put, choose, real and imag copy runs of elements instead of one
element at a time since 1.0.0; they give NumPy's results for every element size and layout."""

import numers as nr
import pytest

np = pytest.importorskip("numpy")

R = np.random.default_rng(31)
DTYPES = ["i1", "u2", "f2", "i4", "f4", "i8", "f8", "c8", "c16", "?", "U3", "S5", "M8[s]"]


def sample(shape, dtype):
    n = int(np.prod(shape))
    base = R.integers(0, 120, n)
    if dtype.startswith("U") or dtype.startswith("S"):
        x = np.array([str(v) for v in base]).astype(dtype)
    elif dtype == "?":
        x = base % 2 == 0
    elif dtype.startswith("c"):
        x = (base + 1j * base[::-1]).astype(dtype)
    else:
        x = base.astype(dtype)
    return x.reshape(shape)


def same(ours, want):
    ours = np.asarray(ours)
    assert ours.dtype == want.dtype and ours.shape == want.shape
    np.testing.assert_array_equal(ours, want)


@pytest.mark.parametrize("dtype", DTYPES)
def test_roll_fftshift_tile_repeat(dtype):
    for shape in [(1,), (7,), (1000,), (13, 17), (4, 5, 6)]:
        x = sample(shape, dtype)
        views = [x, x[..., ::-1], x[..., ::2]] if x.shape[-1] > 1 else [x]
        if x.ndim > 1:
            views.append(x.T)
        for v in views:
            a = nr.asarray(v)
            for shift in [0, 1, -3, 1001]:
                same(nr.roll(a, shift), np.roll(v, shift))
                same(nr.roll(a, shift, axis=-1), np.roll(v, shift, axis=-1))
            if v.ndim > 1:
                same(nr.roll(a, (1, -2), (0, 1)), np.roll(v, (1, -2), (0, 1)))
            if dtype[0] not in "USM":  # fftshift of strings and dates: not supported before either
                same(nr.fft.fftshift(a), np.fft.fftshift(v))
                same(nr.fft.ifftshift(a), np.fft.ifftshift(v))
            for reps in [1, 3, (2, 1), (1, 2, 2)]:
                same(nr.tile(a, reps), np.tile(v, reps))
            for r in [0, 1, 3]:
                same(a.repeat(r), v.repeat(r))
                same(nr.repeat(a, r, axis=-1), np.repeat(v, r, axis=-1))
            counts = R.integers(0, 3, v.shape[0])
            same(nr.repeat(a, nr.asarray(counts), axis=0), np.repeat(v, counts, axis=0))


@pytest.mark.parametrize("dtype", [d for d in DTYPES if d[0] not in "US?"] + ["U3"])
def test_byteswap(dtype):
    x = sample((12, 9), dtype)
    for v in [x, x.T, x[:, ::2], x[::-1]]:
        same(nr.asarray(v).byteswap(), v.byteswap())
    b = nr.asarray(x.copy())
    b.byteswap(inplace=True)
    same(b, x.byteswap())


@pytest.mark.parametrize("dtype", ["i1", "f2", "i4", "f8", "c16", "?"])
@pytest.mark.parametrize("mode", ["raise", "wrap", "clip"])
def test_put(dtype, mode):
    x = sample((40, 25), dtype)
    idx = R.integers(-1500 if mode != "raise" else -1000, 1500 if mode != "raise" else 1000, 700)
    for vals in [sample((1,), dtype), sample((7,), dtype), sample((3, 4), dtype)[:, ::2]]:
        for target in [x.copy(), x.copy().T]:
            a = nr.asarray(target)
            a.put(nr.asarray(idx), nr.asarray(vals), mode=mode)
            want = target.copy()
            want.put(idx, vals, mode=mode)
            same(a, want)
    a = nr.asarray(x.copy())
    a.put(nr.asarray(idx), 2.5, mode=mode)
    want = x.copy()
    want.put(idx, 2.5, mode=mode)
    same(a, want)


@pytest.mark.parametrize("dtype", ["i1", "f2", "i4", "f8", "c16"])
@pytest.mark.parametrize("mode", ["raise", "wrap", "clip"])
def test_choose(dtype, mode):
    lo, hi = (0, 3) if mode == "raise" else (-5, 8)
    i = R.integers(lo, hi, (30, 20))
    cs = [sample((30, 20), dtype), sample((20,), dtype), sample((30, 20), dtype).T.copy().T[:, ::-1]]
    same(nr.choose(nr.asarray(i), [nr.asarray(c) for c in cs], mode=mode), np.choose(i, cs, mode=mode))
    many = [sample((30, 20), dtype) for _ in range(12)]
    j = R.integers(0, 12, (30, 20))
    same(nr.choose(nr.asarray(j), [nr.asarray(c) for c in many]), np.choose(j, many))
    same(nr.choose(nr.asarray(i % 3), (1.5, nr.asarray(cs[0]), 7)), np.choose(i % 3, (1.5, cs[0], 7)))


def test_real_imag():
    z = sample((5, 6), "c16")
    for v in [z, z.T, 3 + 4j, [1 + 2j, 3j], 2.5, np.float32(1.5)]:
        np.testing.assert_array_equal(np.asarray(nr.real(nr.asarray(v) if isinstance(v, np.ndarray) else v)), np.real(v))
        np.testing.assert_array_equal(np.asarray(nr.imag(nr.asarray(v) if isinstance(v, np.ndarray) else v)), np.imag(v))
    a = nr.asarray(z.copy())
    nr.imag(a)[...] = 0
    assert not np.asarray(a).imag.any()
