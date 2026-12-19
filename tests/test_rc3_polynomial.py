"""numers.polynomial: the classes and the functions of every basis, compared with NumPy's."""

import copy
import pickle
import subprocess
import sys
import warnings

import numers as nr
import pytest

np = pytest.importorskip("numpy")

MODULES = {"polynomial": ("poly", "Polynomial"), "chebyshev": ("cheb", "Chebyshev"), "legendre": ("leg", "Legendre"),
           "laguerre": ("lag", "Laguerre"), "hermite": ("herm", "Hermite"), "hermite_e": ("herme", "HermiteE")}


def same(ours, theirs, tol=1e-9):
    if isinstance(theirs, (tuple, list)):
        assert type(ours) is type(theirs) and len(ours) == len(theirs)
        for a, b in zip(ours, theirs):
            same(a, b, tol)
    elif hasattr(theirs, "coef"):
        assert type(ours).__name__ == type(theirs).__name__ and ours.symbol == theirs.symbol
        same([ours.coef, ours.domain, ours.window], [theirs.coef, theirs.domain, theirs.window], tol)
    elif isinstance(theirs, (np.ndarray, np.generic, float)):
        got, want = np.asarray(ours), np.asarray(theirs)
        assert got.shape == want.shape
        if want.dtype.kind == "c" and not want.imag.any():
            want = want.real  # numers gives real roots as real
            got = got.real
        assert got.dtype == want.dtype, (got, want)
        np.testing.assert_allclose(got, want, rtol=tol, atol=tol)
    else:
        assert ours == theirs


def compare(code, tol=1e-9, **names):
    """``code`` gives the same for both, or the same type and text of an error."""
    def run(xp):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                return eval(code, {"xp": xp, **{k: v(xp) for k, v in names.items()}})
            except Exception as e:
                return e
    ours, theirs = run(nr), run(np)
    if isinstance(theirs, Exception) or isinstance(ours, Exception):
        assert type(ours).__name__ == type(theirs).__name__, (ours, theirs)
        if not isinstance(theirs, (ZeroDivisionError, np.exceptions.AxisError)) and "inhomogeneous" not in str(theirs) and "operands" not in str(theirs):
            assert str(ours).replace("numers", "numpy") == str(theirs)
    else:
        same(ours, theirs, tol)


FUNCTIONS = ["add(a,b)", "sub(a,b)", "sub(b,a)", "mul(a,b)", "mul(a,z)", "mul([0],a)", "div(a,b)", "div(b,a)", "div(a,[2])", "div(a,[0])", "div(a,z)", "pow(b,3)", "pow(b,0)", "pow(b,1)", "pow(b,-1)", "pow(b,1.5)", "pow(b,20)", "pow(b,20,maxpower=None)", "mulx(a)", "mulx([0])", "mulx(z)", "line(2,3)", "line(2.,0)", "fromroots([1,2,-.5])", "fromroots([])", "fromroots([1j,-1j])", "trim([1,2,0,1e-9],1e-8)", "trim([0,0])", "trim(a,-1)", "roots(a)", "roots([1])", "roots([1,2])", "roots([2,-3,.5,0])", "companion(a)", "companion([1,2])", "companion([1])", "companion(z)", "der(a)", "der(a,2,3)", "der(a,0)", "der(a,9)", "der(c2,axis=1)", "der(c2,1,2)", "der(a,-1)", "der(a,1.5)", "der(a,axis=3)", "der(z,2,2j)", "int(a)", "int(a,2,[1,2],.5,3)", "int(a,1,4)", "int(a,0)", "int([0],2,[1,2])", "int(c2,axis=1,k=3)", "int(c2)", "int(a,-1)", "int(a,1,[1,2])", "int(a,1,lbnd=[1])", "int(a,1,scl=[1])", "int(a,1.5)", "int(z,2,[1j])", "val(x,a)", "val(.5,a)", "val(2,[1,2])", "val(x,c2)", "val(x[:3],c2.T,tensor=False)", "val(x,z)", "val(1j,a)", "val([1,2],a)", "val([],a)", "val(x.astype('f4'),[1,2])", "val(x,xp.ones(3,'f4'))", "val(.1,xp.ones(3,'f4'))", "val(x[:2],xp.ones((3,3)),tensor=False)", "val2d(x,x,c2)", "val2d(x,x[:2],c2)", "val3d(x,x,x,c3)", "valnd((x,x,x),c3)", "valnd((x,x[:1],x,x),c3)", "grid2d(x,x[:2],c2)", "grid3d(x,x[:2],x,c3)", "vander(x,3)", "vander(x,0)", "vander(.5,2)", "vander(x.reshape(2,2),2)", "vander(x*1j,3)", "vander(x,-1)", "vander(x,1.5)", "vander(x.astype('f4'),2)", "vander2d(x,x,[1,2])", "vander3d(x,x,x,[1,2,1])", "vander2d(x,x,[1])", "vander2d(x,x[:2],[1,2])", "fit(xs,ys,3)", "fit(xs,ys,[0,2])", "fit(xs,ys,2,w=xs+3)", "fit(xs,ys*1j,2)", "fit(xs*1j,ys,2)", "fit(xs,ys,2,full=True)[0]", "fit(xs,xp.stack([ys,xs],1),2)", "fit(xs,ys,2,full=True)[1][0]", "fit(xs,ys,[])", "fit(xs,ys,-1)", "fit([[1]],[1],0)", "fit([],[],0)", "fit([1],[[[1]]],0)", "fit([1,2],[1],0)", "fit([1],[1],0,w=[[1]])", "fit([1],[1],0,w=[1,2])", "fit(xs,ys,1.)", "fit(xs.astype('f4'),ys.astype('f4'),1)", "zero", "one", "x", "domain", "add(xp.ones(2,'f4'),xp.ones(1,'f4'))", "mul(xp.ones(2,'F'),[1])", "add([],a)", "add([[1]],a)", "add([True],a)"]


@pytest.mark.parametrize("module", MODULES)
@pytest.mark.parametrize("code", FUNCTIONS)
def test_functions(module, code):
    compare(f"xp.polynomial.{module}.{MODULES[module][0]}{code}", 1e-5 if "'f4'" in code else 1e-9,
            a=lambda xp: [1, -2, .5, 3], b=lambda xp: [.5, 1.5, -1], z=lambda xp: [1j, 2, 1 - 1j],
            x=lambda xp: xp.array([-.7, .1, .4, .9]), xs=lambda xp: xp.linspace(-1, 1, 9),
            ys=lambda xp: xp.cos(xp.linspace(-1, 1, 9) * 3), c2=lambda xp: xp.arange(12.).reshape(4, 3) - 4,
            c3=lambda xp: xp.arange(24.).reshape(2, 3, 4) % 7)


@pytest.mark.parametrize("module", list(MODULES)[1:])
def test_conversions_and_quadrature(module):
    p = MODULES[module][0]
    for c in ([1], [1, 2], [1, 2, 3, 4, 5], [1j, 0, 2, 1]):
        compare(f"xp.polynomial.{module}.{p}2poly({c})")
        compare(f"xp.polynomial.{module}.poly2{p}({c})")
    for n in (1, 2, 5, 20, 100):
        x, w = getattr(getattr(nr.polynomial, module), f"{p}gauss")(n)
        x0, w0 = getattr(getattr(np.polynomial, module), f"{p}gauss")(n)
        np.testing.assert_allclose(np.asarray(x), x0, rtol=1e-10, atol=1e-13)
        np.testing.assert_allclose(np.asarray(w), w0, rtol=1e-7, atol=1e-14)
    for code in ("gauss(0)", "gauss(1.5)", "weight(xp.array([-.5, 0, .5]))", "weight(.25)", "weight(xp.ones(2, 'f4') / 2)"):
        compare(f"xp.polynomial.{module}.{p}{code}", 1e-6)


def test_only_one_basis_has():
    for code in ("polyvalfromroots([1., 2], [[1, 2], [3, 4]])", "polyvalfromroots([1., 2], [[1, 2], [3, 4]], tensor=False)",
                 "polyvalfromroots([1], [1], tensor=False)", "polyvalfromroots(1, 1)", "polyvalfromroots(1j, [1, 2])"):
        compare(f"xp.polynomial.polynomial.{code}")
    for code in ("chebpts1(5)", "chebpts1(0)", "chebpts1(1.5)", "chebpts2(5)", "chebpts2(1)", "chebinterpolate(xp.exp, 4)",
                 "chebinterpolate(xp.exp, -1)", "chebinterpolate(xp.exp, 1.)", "chebinterpolate(xp.power, 3, (2,))",
                 "Chebyshev.interpolate(xp.cos, 5, domain=[0, 2])"):
        compare(f"xp.polynomial.chebyshev.{code}")
    assert not hasattr(nr.polynomial.polynomial, "polygauss") and not hasattr(nr.polynomial.legendre, "chebpts1")


def test_the_same_names():
    for module in MODULES:
        ours, theirs = getattr(nr.polynomial, module), getattr(np.polynomial, module)
        names = set(theirs.__all__)
        assert {n for n in names if not hasattr(ours, n)} == set()
    assert {n for n in np.polynomial.__all__ if not hasattr(nr.polynomial, n)} == set()


METHODS = ["p+q", "p-q", "p*q", "p//q", "p%q", "divmod(p,q)", "p**2", "p+1", "1+p", "1-p", "[1,2]+p", "p-[1,2]", "2*p", "p*[1,1]", "p/2", "p/[1]", "p/True", "1/p", "divmod([1,2,3,4,5],p)", "[1,2,3,4,5]//p", "[1,2,3]%p", "p//[0]", "-p", "+p", "p+other", "p+moved", "p(.5)", "p(xs)", "p([1,2])", "p(q)", "p(other)", "p(1j)", "p.deriv()", "p.deriv(2)", "p.integ()", "p.integ(2,[1,2],.5)", "p.roots()", "p.degree()", "p.cutdeg(1)", "p.trim(10)", "p.truncate(2)", "p.truncate(0)", "p.truncate(1.5)", "p.linspace(5)", "p.linspace(5,[0,1])", "p.convert()", "p.convert(kind=P)", "p.convert(domain=[0,1],window=[-2,2])", "p.mapparms()", "p.copy()", "p==p", "p==q", "p!=q", "p==other", "p==p.copy()", "p.has_samecoef(q)", "p.has_samedomain(q)", "p.has_samewindow(q)", "p.has_sametype(q)", "len(p)", "list(p)[0]", "hash(p)", "p**-1", "p**101", "C.fit(xs,ys,3)", "C.fit(xs,ys,3,domain=[])", "C.fit(xs,ys,[1,3],full=True)[0]", "C.fit([1,1],[2,2.1],0)", "C.fit(xs,ys,2,window=[0,1],symbol='t')", "C.fromroots([1,2,3])", "C.fromroots([1,2,3],domain=None)", "C.fromroots([1,2],[0,4],[0,1])", "C.identity()", "C.identity([0,5])", "C.basis(3)", "C.basis(-1)", "C.basis(2,[0,1])", "C.cast(P([1,2,3]))", "C.cast(p,domain=[0,1])", "C([1],domain=[1])", "C([1],window=[1,2,3])", "C([1],symbol='1x')", "C([1],symbol=3)", "C([])", "C([[1]])", "C([1,2,3],domain=[0,1j])(2)", "p.domain", "p.window", "C.domain", "C.window", "C.basis_name", "C.maxpower"]


@pytest.mark.parametrize("module", MODULES)
@pytest.mark.parametrize("code", METHODS)
def test_classes(module, code):
    cls = MODULES[module][1]
    compare(code, C=lambda xp: getattr(xp.polynomial, cls), P=lambda xp: xp.polynomial.Polynomial,
            p=lambda xp: getattr(xp.polynomial, cls)([1, 2, -3, .5], [-2, 3]),
            q=lambda xp: getattr(xp.polynomial, cls)([1, -2], [-2, 3]),
            moved=lambda xp: getattr(xp.polynomial, cls)([1, -2], [0, 3]),
            other=lambda xp: (xp.polynomial.Legendre if cls != "Legendre" else xp.polynomial.Hermite)([1, 2], [-2, 3]),
            xs=lambda xp: xp.linspace(-1, 1, 9), ys=lambda xp: xp.cos(xp.linspace(-1, 1, 9) * 3))


TEXTS = ["f([1, 2, 3])", "f([-1, 0, -3.5, 1e-9])", "f([1.5])", "f([1j, 2, 3 - 1j])", "f([1, 2, 3], [0, 1])", "f([1, 2], [0, 4], symbol='t')",
         "f(list(range(15)))", "f([float('nan'), float('inf'), -float('inf')])", "f([1e10, 123456789.5, .1234567891234])",
         "f(xp.ones(3, 'f4') / 3)", "f([1, 2], [-3, 3])"]


@pytest.mark.parametrize("module", MODULES)
def test_text(module):
    cls = MODULES[module][1]
    for code in TEXTS:
        ours, theirs = (eval(code, {"f": getattr(xp.polynomial, cls), "xp": xp}) for xp in (nr, np))
        for options in ({}, {"precision": 3}, {"floatmode": "fixed", "precision": 4}, {"linewidth": 30}, {"sign": "+"}):
            with nr.printoptions(**options), np.printoptions(**options):
                assert repr(ours) == repr(theirs)
                for style in ("", "ascii", "unicode"):
                    assert format(ours, style) == format(theirs, style), (code, options)
                assert str(ours) == str(theirs)
                assert ours._repr_latex_() == theirs._repr_latex_()
        with pytest.raises(ValueError, match="Unsupported format string '.2f'"):
            f"{ours:.2f}"


def test_default_printstyle():
    p = nr.polynomial.Chebyshev([1, 2])
    default = str(p)
    try:
        nr.polynomial.set_default_printstyle("ascii")
        assert str(p) == f"{p}" == "1.0 + 2.0 T_1(x)"
        nr.polynomial.set_default_printstyle("unicode")
        assert str(p) == "1.0 + 2.0·T₁(x)" and f"{p:ascii}" == "1.0 + 2.0 T_1(x)"
        with pytest.raises(ValueError, match="Unsupported format string 'latex'"):
            nr.polynomial.set_default_printstyle("latex")
    finally:
        nr.polynomial.set_default_printstyle("unicode" if "₁" in default else "ascii")


def test_objects():
    for module, (p, cls) in MODULES.items():
        series = getattr(nr.polynomial, cls)([1, 2, 3], [0, 1], symbol="z")
        for other in (copy.copy(series), copy.deepcopy(series), pickle.loads(pickle.dumps(series))):
            assert other == series and type(other) is type(series)
        assert type(series).__module__ == f"numers.polynomial.{module}" and isinstance(series, type(series))
        f = getattr(getattr(nr.polynomial, module), p + "val")
        assert pickle.loads(pickle.dumps(f)) is f and f.__name__ == p + "val"
        for a in (nr.ones(2), np.ones(2), nr.float64(2), np.float64(2)):
            assert type(a + series) is type(series * a) is type(series)


def test_rank_warning():
    for fit in (nr.polynomial.Polynomial.fit, nr.polynomial.legendre.legfit, nr.polyfit):
        with pytest.warns(nr.exceptions.RankWarning, match="may be poorly conditioned"):
            fit([1, 1], [2, 2.1], 1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fit([1, 1], [2, 2.1], 1, full=True)


@pytest.mark.parametrize("code", [
    "polyfit(x, y * 1j, 2)", "polyfit(x * 1j, y, 2)", "polyfit(x, y, 2, cov=True)", "polyfit(x * (1 + 1j), y, 2, cov='unscaled')",
    "polyfit(x, y * 1j, 2, w=x + 2)"])
def test_legacy_complex_fits(code):
    compare(f"xp.{code}", x=lambda xp: xp.linspace(-1, 1, 7), y=lambda xp: xp.exp(xp.linspace(-1, 1, 7)))


def test_without_numpy():
    code = ("import sys; sys.modules['numpy'] = None; from numers.polynomial import Polynomial, chebyshev; "
            "import numers.polynomial.legendre as leg; p = Polynomial([1, 2, 3]); "
            "assert p(2) == 17 and str(p.deriv()) and chebyshev.chebmul([0, 1], [0, 1]).tolist() == [.5, 0, .5] and leg.legval(1, [1, 2]) == 3")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_complex_scales_of_real_series():
    # NumPy raises UFuncTypeError, as it scales the real coefficients in place.
    assert nr.polynomial.polynomial.polyder([1, 2, 3], 1, 2j).tolist() == [4j, 12j]
    assert nr.polynomial.polynomial.polyint([1, 2], 1, scl=2j).tolist() == [0, 2j, 2j]
