"""Polynomials (expected values checked against NumPy 2.x; legacy results are float64 here)."""

import pytest

import numers as nr
from numers.polynomial import chebyshev, hermite, laguerre, legendre, polynomial


def test_legacy():
    assert nr.poly([1, 2]).tolist() == [1.0, -3.0, 2.0] and sorted(nr.roots([1, -3, 2]).tolist()) == [1.0, 2.0]
    assert nr.polyval([1, 2, 3], 2) == 11.0 and nr.polyval([1, 2, 3], [0, 1]).tolist() == [3.0, 6.0]
    assert nr.polyadd([1, 2], [1]).tolist() == [1, 3] and nr.polysub([1, 2], [1]).tolist() == [1, 1]
    assert nr.polymul([1, 1], [1, -1]).tolist() == [1, 0, -1]
    q, r = nr.polydiv([1, -3, 2], [1, -1])
    assert q.tolist() == [1.0, -2.0] and r.tolist() == [0.0]
    assert nr.polyder([1, 2, 3]).tolist() == [2, 2] and nr.polyint([2, 2]).tolist() == [1.0, 2.0, 0.0]
    assert nr.polyint([1], 2, k=[1, 2]).tolist() == [0.5, 1.0, 2.0]
    assert nr.polyfit([0, 1, 2], [1, 3, 5], 1).tolist() == pytest.approx([2.0, 1.0])
    coef, res, rank, sv, rcond = nr.polyfit([0, 1, 2, 3], [1, 3, 5, 8], 1, full=True)
    assert coef.tolist() == pytest.approx([2.3, 0.8]) and rank == 2 and res.tolist() == pytest.approx([0.3])
    _, cov = nr.polyfit([0, 1, 2, 3], [1, 3, 5, 8], 1, cov=True)
    assert cov.shape == (2, 2)


def test_series():
    assert polynomial.polyval(2, [1, 2, 3]) == 17.0
    assert chebyshev.chebval([0.5], [1, 2, 3]).tolist() == [0.5]
    assert legendre.legadd([1, 2], [1]).tolist() == [2.0, 2.0]
    assert hermite.hermder([1, 2, 3]).tolist() == [4.0, 12.0]
    assert laguerre.lagvander([0.5, 1], 2).tolist() == [[1.0, 0.5, 0.125], [1.0, 0.0, -0.5]]
    assert chebyshev.chebsub([1, 2], [1, 2, 3]).tolist() == [0.0, 0.0, -3.0]
    assert nr.polynomial.hermite_e.hermefit([0, 1, 2, 3], [1, 2, 0, 1], 2).tolist() == pytest.approx([1.3, -0.2, 0.0], abs=1e-12)
    with pytest.raises(AttributeError):
        nr.polynomial.Polynomial
