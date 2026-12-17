"""Golden cases for the Track C tests (`tests/track_c_*.rs`), produced by NumPy.

Run from this directory: `python3 gen_track_c_cases.py`. The outputs are committed, so the
tests never need NumPy.
"""

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "track_c")
os.makedirs(OUT, exist_ok=True)


def path(name):
    return os.path.join(OUT, name)


def npz():
    arrays = dict(
        a=np.arange(6.0).reshape(2, 3),
        b=np.asfortranarray(np.arange(6, dtype=np.int32).reshape(2, 3)),
        c=np.array(1 + 2j),
        d=np.array([True, False, True]),
        e=np.zeros((0, 3), np.uint16),
    )
    np.savez(path("savez.npz"), **arrays)
    np.savez_compressed(path("savez_compressed.npz"), **arrays)


PRINTF = [
    "%.18e", "%d", "%i", "%5d", "%-5d|", "%+d", "% d", "%05d", "%f", "%.0f", "%#.0f",
    "%10.3f", "%-10.3f|", "%+.2f", "%010.2f", "%e", "%.2e", "%E", "%12.4e", "%g", "%.3g",
    "%#g", "%G", "%.10g", "%s", "%.3s", "%8s",
]
VALUES = [0.0, -0.0, 1.0, -1.5, 0.1, 2.5, 3.25, 123456.789, 1e-5, 1e16, -7.0e-300,
          float("inf"), float("-inf"), float("nan")]


def printf():
    with open(path("printf.txt"), "w") as f:
        for fmt in PRINTF:
            for v in VALUES:
                if fmt[-1] in "di" or fmt[-2:] in ("d|",):
                    if v != v or v in (float("inf"), float("-inf")):
                        continue
                f.write(f"{fmt}\t{v!r}\t{fmt % np.float64(v)}\n")


def savetxt():
    a = np.array([[1.5, -2.0, 1e-7], [np.pi, 0.0, -1e20]])
    np.savetxt(path("savetxt_default.txt"), a)
    np.savetxt(path("savetxt_cols.txt"), a, fmt=["%d", "%.3f", "%g"], delimiter=",",
               header="x,y\nz", footer="end", comments="// ")
    np.savetxt(path("savetxt_complex.txt"), np.array([1 + 2j, -0.5 - 1j]), fmt="%.2f")


def poly():
    P = np.polynomial
    x = np.linspace(-1.0, 2.0, 9)
    y = np.cos(x) + 0.1 * x**3
    y2 = np.stack([y, np.sin(3 * x)], axis=1)
    w = np.linspace(0.5, 1.5, 9)
    c = np.array([0.5, -1.0, 2.0, 0.25, -0.75])
    rows = {}
    coef, res, rank, sv, rc = np.polyfit(x, y, 3, full=True)
    rows.update(fit_coef=coef, fit_res=res, fit_rank=[rank], fit_sv=sv, fit_rcond=[rc])
    rows["fit_cov"] = np.polyfit(x, y, 3, cov=True)[1].ravel()
    rows["fit_cov_unscaled"] = np.polyfit(x, y, 3, cov="unscaled")[1].ravel()
    rows["fit_w_coef"] = np.polyfit(x, y, 2, w=w)
    c2, cov2 = np.polyfit(x, y2, 2, cov=True)
    rows.update(fit2_coef=c2.ravel(), fit2_cov=cov2.ravel())
    rows["roots_real"] = np.sort(np.roots([1.0, -6.0, 11.0, -6.0]))
    rc = np.sort_complex(np.roots([1.0, 0.0, 4.0, 0.0, 0.0]))
    rows["roots_complex"] = np.stack([rc.real, rc.imag], axis=1).ravel()
    rows["poly"] = np.poly([1.0, 2.0, 3.0])
    rows["poly_matrix"] = np.poly(np.array([[1.0, 2.0], [3.0, 4.0]]))
    q, r = np.polydiv([1.0, 2.0, 3.0, 4.0], [2.0, 1.0])
    rows.update(div_q=q, div_r=r)
    rows["polyint"] = np.polyint([3.0, 2.0, 1.0], m=2, k=[1.0, 2.0])
    rows["polyval"] = np.polyval([3.0, 0.0, -1.0], x)
    for name, mod in [("power", P.polynomial), ("chebyshev", P.chebyshev),
                      ("legendre", P.legendre), ("laguerre", P.laguerre),
                      ("hermite", P.hermite), ("hermite_e", P.hermite_e)]:
        pre = {"power": "poly", "chebyshev": "cheb", "legendre": "leg",
               "laguerre": "lag", "hermite": "herm", "hermite_e": "herme"}[name]
        rows[name + "_val"] = getattr(mod, pre + "val")(x, c)
        rows[name + "_der"] = getattr(mod, pre + "der")(c, m=2, scl=0.5)
        rows[name + "_fit"] = getattr(mod, pre + "fit")(x, y, 3)
        rows[name + "_add"] = getattr(mod, pre + "add")(c, [1.0, 1.0, -2.0, -0.25, 0.75])
    rows["x"] = x
    rows["y"] = y
    rows["y2b"] = y2[:, 1]
    rows["w"] = w
    rows["c"] = c
    with open(path("poly.txt"), "w") as f:
        for k, v in rows.items():
            f.write(k + "\t" + " ".join(repr(float(t)) for t in np.ravel(v)) + "\n")


def messages():
    from numpy.testing import (assert_allclose, assert_almost_equal, assert_approx_equal,
                               assert_array_equal, assert_array_less, assert_array_max_ulp)
    a = np.array
    cases = [
        ("allclose", assert_allclose, (a([1.0, 2.0, 3.1]), a([1.0, 2.0, 3.0])), {}),
        ("allclose_nan", assert_allclose, (a([1.0, np.nan, 3.0]), a([1.0, 2.0, 3.0])), dict(rtol=1e-3)),
        ("allclose_shapes", assert_allclose, (a([[1.0, 2.0], [3.0, 4.0]]), a([1.0, 2.5])), dict(atol=0.1)),
        ("allclose_inf", assert_allclose, (a([1.0, np.inf]), a([1.0, -np.inf])), {}),
        ("equal_int", assert_array_equal, (a([1, 2, 3]), a([1, 2, 4])), {}),
        ("equal_shapes", assert_array_equal, (a([1, 2, 3]), a([1, 2])), {}),
        ("equal_nan", assert_array_equal, (a([1.0, np.nan]), a([1.0, 1.0])), {}),
        ("equal_strict", assert_array_equal, (a([1, 2]), a([1.0, 2.0])), dict(strict=True)),
        ("equal_scalar", assert_array_equal, (a([1, 2, 3]), a(2)), {}),
        ("equal_bool", assert_array_equal, (a([True, False]), a([True, True])), {}),
        ("less", assert_array_less, (a([1.0, 5.0]), a([2.0, 3.0])), {}),
        ("almost", assert_almost_equal, (a([1.0, 2.0]), a([1.0, 2.001])), dict(decimal=4)),
        ("approx", assert_approx_equal, (1.234, 1.235), dict(significant=4)),
        ("ulp", assert_array_max_ulp, (a([1.0]), a([1.0 + 4e-16])), dict(maxulp=1)),
    ]
    with open(path("messages.txt"), "w") as f:
        for name, fn, args, kw in cases:
            try:
                fn(*args, **kw)
                msg = "PASS"
            except AssertionError as e:
                msg = str(e)
            f.write(name + "\t" + msg.replace("\n", "\\n") + "\n")


def formats():
    rows = []
    vals = [0.0, -0.0, 1.0, 0.1, 1.5, -2.25, 123456.789, 1e-7, 1e22, 5e-324, 2.0**60,
            np.float32(0.1), np.float32(16777216.0), np.nan, np.inf, -np.inf]
    pos = [dict(), dict(precision=3), dict(precision=3, unique=False), dict(trim="."),
           dict(trim="0"), dict(trim="-"), dict(sign=True), dict(pad_left=5, pad_right=4),
           dict(precision=4, fractional=False), dict(min_digits=5),
           dict(precision=2, unique=False, trim="-")]
    sci = [dict(), dict(precision=3), dict(precision=3, unique=False), dict(trim="-"),
           dict(exp_digits=3), dict(sign=True, pad_left=4), dict(min_digits=4)]
    for v in vals:
        kind = "f32" if isinstance(v, np.float32) else "f64"
        for i, kw in enumerate(pos):
            rows.append(f"pos\t{i}\t{kind}\t{float(v)!r}\t{np.format_float_positional(v, **kw)}")
        for i, kw in enumerate(sci):
            rows.append(f"sci\t{i}\t{kind}\t{float(v)!r}\t{np.format_float_scientific(v, **kw)}")
    for n in [0, 5, -5, 255, -256, 2**40]:
        for base, pad in [(2, 0), (16, 0), (36, 3), (10, 2)]:
            rows.append(f"base\t{n}\t{base}\t{pad}\t{np.base_repr(n, base, pad)}")
        for width in [None, 10]:
            try:
                out = np.binary_repr(n, width)
            except ValueError:
                out = "ERR"
            rows.append(f"bin\t{n}\t{width}\t-\t{out}")
    rows.append(f"bin\t-128\t8\t-\t{np.binary_repr(-128, 8)}")
    rows.append(f"bin\t-129\t8\t-\t{'ERR'}")
    rows.append(f"base\t0\t2\t3\t{np.base_repr(0, 2, 3)}")
    with open(path("formats.txt"), "w") as f:
        f.write("\n".join(rows) + "\n")


npz()
formats()
messages()
printf()
savetxt()
poly()
