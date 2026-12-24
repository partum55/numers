"""What IDEs and type checkers see: the stubs name every public name, mypy accepts code using numers, and every
public callable has a docstring."""

import ast
import importlib
import importlib.util
import pathlib
import subprocess
import sys
import textwrap
import types

import numers
import pytest

PKG = pathlib.Path(numers.__file__).parent
STUBS = {".".join(("numers", *p.relative_to(PKG).with_suffix("").parts)).removesuffix(".__init__"): p
         for p in PKG.rglob("*.pyi")}


def public(mod):
    return getattr(mod, "__all__", None) or [n for n in dir(mod) if not n.startswith("_")]


def stub_names(path):
    names = set()
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.AnnAssign):
            names.add(node.target.id)
        elif isinstance(node, ast.TypeAlias):
            names.add(node.name.id)
        elif isinstance(node, ast.Assign):
            names |= {t.id for t in node.targets}
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {a.asname for a in node.names if a.asname}
    return names


def test_py_typed_and_every_module_has_a_stub():
    assert (PKG / "py.typed").exists()
    subs = {f"numers.{n}" for n in public(numers) if isinstance(getattr(numers, n), types.ModuleType)}
    assert subs <= set(STUBS), subs - set(STUBS)


@pytest.mark.parametrize("modname", sorted(STUBS))
def test_stub_names_every_public_name(modname):
    missing = set(public(importlib.import_module(modname))) - stub_names(STUBS[modname])
    assert not missing, f"not in {STUBS[modname].name}: {sorted(missing)}; run tools/gen_stubs.py"


@pytest.mark.filterwarnings("ignore:`NBitBase` is deprecated:DeprecationWarning")
@pytest.mark.parametrize("modname", sorted(STUBS))
def test_public_callables_have_docstrings(modname):
    mod = importlib.import_module(modname)
    bare = [n for n in public(mod) if callable(o := getattr(mod, n)) and getattr(o, "__module__", "") != "ctypes"
            and not (isinstance(o.__doc__, str) and o.__doc__.strip())]
    assert not bare, bare


def test_array_methods_have_docstrings():
    bare = [n for n in dir(numers.Array) if not n.startswith("_") and not (getattr(numers.Array, n).__doc__ or "")]
    assert not bare, bare
    assert "numpy.ndarray.sum.html" in numers.Array.sum.__doc__ and "numpy.sin.html" in numers.sin.__doc__
    assert numers.ufunc.__doc__.startswith("A function") and numers.sin.__doc__ != numers.cos.__doc__


@pytest.mark.skipif(importlib.util.find_spec("mypy") is None, reason="mypy is not installed")
def test_mypy_accepts_code_using_numers(tmp_path):
    sample = tmp_path / "sample.py"
    sample.write_text(textwrap.dedent("""
        from typing import Any

        import numers as np
        import numers.typing as npt
        from numers import linalg

        a: np.ndarray = np.arange(6.0).reshape(2, 3)
        b = np.sin(a) + np.add(a, 1) * np.pi
        c = np.sum(b, axis=0).tolist()
        n = linalg.norm(a) + np.fft.rfft(a).real.max()
        rng = np.random.default_rng(0)
        x = rng.normal(size=3) @ np.ones(3)
        np.testing.assert_allclose(a, a)
        p = np.polynomial.Polynomial([1, 2])(a)
        dt: np.dtype = a.dtype
        f = np.float64(1.5) + np.int8(2)
        np.sin.reduce(a)
        m: np.ndarray[tuple[int, int], np.dtype[np.int8]] = np.zeros((2, 2), "i1")
        h: np.floating[Any] = np.float64(1)

        def scale(x: npt.ArrayLike, d: npt.DTypeLike = None) -> npt.NDArray[np.float64]:
            return np.asarray(x, dtype=d) * 2

        scale([1, 2], "f8").sum() + scale(a, np.float32)[0] + scale(3, a.dtype)
        np.emath.sqrt(-1) + np.lib.stride_tricks.as_strided(a, (2,))
        isinstance(a.dtype, np.dtypes.Float64DType)
    """))
    done = subprocess.run([sys.executable, "-m", "mypy", "--no-incremental", "--cache-dir", str(tmp_path / "c"),
                           str(sample)], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    sample.write_text("import numers\nnumers.definitely_a_typo\n")
    done = subprocess.run([sys.executable, "-m", "mypy", "--no-incremental", "--cache-dir", str(tmp_path / "c"),
                           str(sample)], capture_output=True, text=True, check=False)
    assert 'Module has no attribute "definitely_a_typo"' in done.stdout, done.stdout + done.stderr
