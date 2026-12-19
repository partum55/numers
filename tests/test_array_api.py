"""What the array API standard asks for beyond NumPy's functions, and NumPy's results where it agrees."""

import warnings

import numers as nr
import pytest

np = pytest.importorskip("numpy")
BIG, HUGE = 2**300, 10**400


def outcome(xp, code):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            r = eval(code, {"xp": xp, "BIG": BIG, "HUGE": HUGE})
        except Exception as e:
            return type(e)
    r = np.asarray(r)
    return r.dtype.name, r.shape, r.tolist()


def test_namespace_info():
    ours, theirs = nr.__array_namespace_info__(), np.__array_namespace_info__()
    assert ours.capabilities() == theirs.capabilities()
    assert (ours.default_device(), ours.devices()) == ("cpu", ("cpu",))

    def names(d):
        return {k: np.dtype(v.name if isinstance(v, nr.dtype) else v).name for k, v in d.items()}

    assert names(ours.default_dtypes()) == names(theirs.default_dtypes())
    kinds = ["bool", "signed integer", "unsigned integer", "integral", "real floating", "complex floating", "numeric"]
    for kind in [None, *kinds, ("bool", "integral"), ()]:
        assert names(ours.dtypes(kind=kind)) == names(theirs.dtypes(kind=kind))
    for call in (lambda: ours.dtypes(kind="text"), lambda: ours.dtypes(device="gpu"), lambda: ours.default_dtypes(device="gpu")):
        with pytest.raises(ValueError):
            call()


def test_api_version():
    a = nr.ones(2)
    assert a.__array_namespace__() is nr
    for version in (None, "2021.12", "2022.12", "2023.12", "2024.12", nr.__array_api_version__):
        assert a.__array_namespace__(api_version=version) is nr
    with pytest.raises(ValueError, match="not supported"):
        a.__array_namespace__(api_version="2020.01")


@pytest.mark.parametrize("code", [
    "xp.asarray([1.0], device=D)", "xp.zeros(2, device=D)", "xp.ones(2, device=D)", "xp.empty(2, device=D)",
    "xp.full(2, 3, device=D)", "xp.arange(3, device=D)", "xp.eye(2, device=D)", "xp.linspace(0, 1, 3, device=D)",
    "xp.zeros_like(xp.ones(2), device=D)", "xp.ones_like(xp.ones(2), device=D)", "xp.empty_like(xp.ones(2), device=D)",
    "xp.full_like(xp.ones(2), 3, device=D)", "xp.astype(xp.ones(2), int, device=D)", "xp.fft.fftfreq(4, device=D)",
    "xp.fft.rfftfreq(4, device=D)",
])
def test_device(code):
    for device in ("cpu", None):
        assert eval(code, {"xp": nr, "D": device}).device == "cpu"
    with pytest.raises(ValueError, match='Only "cpu" is allowed'):
        eval(code, {"xp": nr, "D": "gpu"})


@pytest.mark.parametrize("code", [
    "xp.float64(1) < BIG", "BIG > xp.float64(1)", "xp.float64(1) < HUGE", "xp.array([1.0]) + BIG", "xp.array([1.0]) < -BIG",
    "xp.array([1]) < BIG", "xp.array([1]) > -BIG", "xp.array([1]) != HUGE", "xp.array([1]) + BIG", "xp.float32(1) + BIG",
    "xp.array([1], xp.uint8) == -BIG", "xp.array([2**64 - 1], xp.uint64) == 2**64", "xp.array([1.0]) < HUGE",
    "xp.array([1j]) + BIG", "xp.array([1.0]) ** BIG", "xp.add(1.5, BIG)", "xp.add(1, BIG)", "xp.array([1.0]) < 2**127",
    "xp.where([True, False], 1.0, BIG)", "xp.where([True, False], xp.ones(2), 2**63)", "xp.full(2, BIG, float)",
    "xp.array(BIG, dtype=float)", "xp.array(BIG, dtype=bool)", "xp.float64(BIG)", "xp.float32(BIG)",
    "xp.full_like(xp.array([1.0]), BIG)",
])
def test_big_python_ints(code):
    """An int that no integer dtype holds is a float next to floats, and compares with any integer."""
    assert outcome(nr, code) == outcome(np, code)


PARTS = [0.0, -0.0, 1.0, -1.0, 0.5, 800.0, -800.0, np.inf, -np.inf, np.nan]


@pytest.mark.parametrize("dtype", ["c16", "c8"])
@pytest.mark.parametrize("name", [
    "sqrt", "exp", "log", "log1p", "log2", "log10", "sin", "cos", "tan", "sinh", "cosh", "tanh", "arcsin", "arccos", "arctan",
    "arcsinh", "arccosh", "arctanh", "reciprocal",
])
def test_complex_special_values(name, dtype):
    """Infinities, NaNs, overflow and zeros: C99's values. Signs of zeros and infinities next to a NaN are free."""
    z = np.array([complex(a, b) for a in PARTS for b in PARTS], dtype)
    with np.errstate(all="ignore"), nr.errstate(all="ignore"):
        ours, theirs = np.asarray(getattr(nr, name)(nr.asarray(z))), getattr(np, name)(z)
    free = np.isnan(theirs)
    for a, b in ((ours.real, theirs.real), (ours.imag, theirs.imag)):
        a, b = np.where(free, np.abs(a), a), np.where(free, np.abs(b), b)
        # A 0 may be off by the last digit of the C library's functions.
        np.testing.assert_allclose(a, b, rtol=1e-12 if dtype == "c16" else 1e-5, atol=1e-15)
        number = ~np.isnan(b) & ~free & ((a == 0) == (b == 0))
        np.testing.assert_array_equal(np.signbit(a[number]), np.signbit(b[number]))


@pytest.mark.parametrize("code", [
    "xp.var(xp.arange(4.0), ddof=0.5)", "xp.arange(4.0).std(ddof=1.5)", "xp.var(xp.arange(4), correction=0.5)",
    "xp.nanvar(xp.arange(4.0), ddof=0.5)", "xp.var(xp.arange(4.0).astype('f2'), ddof=0.5)", "xp.var(xp.arange(3.0), ddof=2.5)",
    "xp.var(xp.arange(3.0), ddof=3)", "xp.std(xp.arange(3.0) + 1j, ddof=4)", "xp.nanvar(xp.arange(3.0), ddof=3)",
    "xp.zeros((2, 3))[xp.zeros((0,), bool)]", "xp.zeros((2, 3))[xp.zeros((2, 0), bool)]", "xp.zeros((2, 3))[xp.zeros((1,), bool)]",
    "xp.linalg.eigvals(xp.array([[2.0, 0.0], [0.0, 2.0]]))", "xp.linalg.eig(xp.array([[2.0]], xp.float32)).eigenvectors",
    "xp.linalg.eigvals(xp.zeros((0, 0)))", "xp.trace(xp.array([[2.5 + 1j, 0], [0, 3.9]]), dtype=xp.uint8)",
    "xp.full(5_000_000, 2.5)[::999_999]", "xp.roots([1.0, -2.0, 1.0])",
])
def test_as_numpy(code):
    (a, b) = outcome(nr, code), outcome(np, code)
    if isinstance(b, type):
        assert a is b
        return
    assert a[:2] == b[:2]
    np.testing.assert_allclose(np.array(a[2]), np.array(b[2]), rtol=1e-3 if "f2" in code else 1e-12)


def test_fftfreq_dtype():
    for f in (nr.fft.fftfreq, nr.fft.rfftfreq):
        assert f(5).dtype == nr.float64
        single = f(5, dtype=nr.float32)
        assert single.dtype == nr.float32 and single.tolist() == f(5).astype(nr.float32).tolist()
