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


npz()
printf()
savetxt()
