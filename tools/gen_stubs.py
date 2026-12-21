"""Writes the ``.pyi`` stubs of numers and ``python/numers/_missing.py`` from the built module.

Run it after ``maturin develop`` (with NumPy installed, for the names numers does not have yet):

    python tools/gen_stubs.py

The stubs are loose (every value is ``Any``): their point is that type checkers and IDEs see every name.
"""

import importlib
import inspect
import pathlib
import textwrap
import types

import numers
import numers.matlib  # loaded on first use, but a name of numers
import numpy

ROOT = pathlib.Path(__file__).resolve().parent.parent / "python"
MODULES = ["numers", "numers.exceptions", "numers.fft", "numers.linalg", "numers.random", "numers.testing",
           "numers.polynomial", "numers.polynomial.polyutils", "numers.strings", "numers.char", "numers.rec",
           "numers.lib", "numers.lib.recfunctions", "numers.ma", "numers.matlib", "numers.matrixlib",
           *(f"numers.polynomial.{m}" for m in ("polynomial", "chebyshev", "legendre", "laguerre", "hermite",
                                                 "hermite_e"))]
# Modules whose ``__getattr__`` says which NumPy names are still to come.
MISSING = ["numers", "numers.fft", "numers.linalg", "numers.random"]
SKIP_DUNDERS = {"__doc__", "__module__", "__dict__", "__weakref__", "__slots__", "__qualname__", "__annotations__",
                "__firstlineno__", "__static_attributes__", "__text_signature__", "__new__", "__init__",
                "__init_subclass__", "__subclasshook__", "__class_getitem__", "__getattr__", "__getattribute__",
                "__setattr__", "__delattr__", "__reduce__", "__reduce_ex__", "__dir__", "__sizeof__", "__format__",
                "__match_args__"}

home = {}  # id of a class -> (module, name) where its stub defines it


class _Dots:
    def __repr__(self):
        return "..."


def public(mod):
    return getattr(mod, "__all__", None) or [n for n in dir(mod) if not n.startswith("_")]


def signature(obj, method=False, prepend=None):
    """The signature, with ``...`` for every default and no annotations, ``-> Any``. ``prepend`` names a first
    parameter that the signature leaves out (``self`` of a constructor, ``cls`` of a bound classmethod)."""
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return "(self, *args, **kwargs) -> Any" if method or prepend else "(*args, **kwargs) -> Any"
    params = [p.replace(default=_Dots() if p.default is not p.empty else p.empty, annotation=p.empty)
              for p in sig.parameters.values()]
    if prepend:
        params.insert(0, inspect.Parameter(prepend, inspect.Parameter.POSITIONAL_ONLY))
    return str(sig.replace(parameters=params, return_annotation=sig.empty)) + " -> Any"


def ref(cls, module, imports):
    """How the stub of ``module`` names the class ``cls``."""
    if cls.__module__ == "builtins":
        return f"builtins.{cls.__name__}"
    if id(cls) in home:
        mod, name = home[id(cls)]
        if mod != module:
            imports.add(f"from {mod} import {name} as {name}")
        return name
    return None


def members(cls, bases):
    """The attributes of ``cls`` and of its ancestors that the stub does not inherit from ``bases``."""
    inherited = {k for b in bases for k in b.__mro__}
    seen = {}
    for k in cls.__mro__:
        if k in inherited or k.__module__ == "builtins":
            continue
        for name, v in vars(k).items():
            if name not in seen and (not name.startswith("_") or (name.startswith("__") and name.endswith("__"))):
                seen[name] = v
    return {n: v for n, v in seen.items() if n not in SKIP_DUNDERS}


def class_stub(name, cls, module, imports):
    bases = [b for b in cls.__bases__ if b is not object and ref(b, module, imports)]
    head = ", ".join(ref(b, module, imports) for b in bases)
    lines = [f"class {name}({head}):" if head else f"class {name}:"]
    if cls.__doc__:
        lines.append(f"    {cls.__doc__.strip()!r}")
    if cls.__module__ != "builtins":
        lines.append(f"    def __init__{signature(cls, prepend='self')}: ...".replace(" -> Any", " -> None"))
    for n, v in sorted(members(cls, bases).items()):
        if isinstance(v, (property, types.GetSetDescriptorType, types.MemberDescriptorType)):
            lines += ["    @property", f"    def {n}(self) -> Any: ..."]
        elif isinstance(v, staticmethod):
            lines += ["    @staticmethod", f"    def {n}{signature(v.__func__)}: ..."]
        elif isinstance(v, (classmethod, types.ClassMethodDescriptorType)):
            lines += ["    @classmethod", f"    def {n}{signature(getattr(cls, n), prepend='cls')}: ..."]
        elif callable(v) and n.startswith("__"):  # loose, so they agree with those of builtin bases
            args = "*args: object" if n == "__exit__" else "*args: Any, **kwargs: Any"
            lines.append(f"    def {n}(self, {args}) -> Any: ...")
        elif callable(v):
            lines.append(f"    def {n}{signature(v, method=True)}: ...")
        elif v is not None:
            lines.append(f"    {n}: Any")
    return lines


def module_stub(modname):
    mod = importlib.import_module(modname)
    imports, defs, aliases = set(), [], []
    names = public(mod)
    objs = {n: getattr(mod, n) for n in names}
    # Classes first, bases before subclasses, so that the stub reads top-down.
    classes = [(n, o) for n, o in objs.items() if isinstance(o, type)]
    classes.sort(key=lambda t: (len(t[1].__mro__), t[0] != t[1].__name__))
    for n, o in classes:
        known = home.get(id(o))
        if known and known != (modname, n):
            if known[0] == modname:
                aliases.append(f"{n} = {known[1]}")
            elif n == known[1]:
                imports.add(f"from {known[0]} import {n} as {n}")
            else:
                # An import under another name is private in a stub: import it plainly, then alias it.
                imports.add(f"from {known[0]} import {known[1]} as _{known[1]}")
                aliases.append(f"{n} = _{known[1]}")
        elif o.__module__ == "builtins":
            aliases.append(f"{n} = builtins.{o.__name__}")
        elif not o.__module__.startswith("numers"):
            imports.add(f"from {o.__module__} import {o.__qualname__} as {n}")
        else:
            home[id(o)] = (modname, n)
            defs += class_stub(n, o, modname, imports) + [""]
    for n, o in objs.items():
        if isinstance(o, type):
            continue
        if isinstance(o, types.ModuleType):
            parent, _, leaf = o.__name__.rpartition(".")
            if parent == modname:
                imports.add(f"from . import {leaf} as {n}")
            elif parent == "numers" and leaf == n:
                imports.add(f"from numers import {leaf} as {n}")
            else:
                imports.add(f"import {o.__name__} as {n}")
        elif isinstance(o, numers.ufunc):
            defs.append(f"{n}: {ref(numers.ufunc, modname, imports)}")
        elif inspect.isroutine(o):
            defs.append(f"def {n}{signature(o)}: ...")
        elif o is None:
            defs.append(f"{n}: None")
        else:
            t = ref(type(o), modname, imports)
            defs.append(f"{n}: {t or 'Any'}")
    text = "\n".join(defs + aliases)
    std = [i for i, used in (("import builtins", "builtins." in text), ("from typing import Any", "Any" in text))
           if used]
    ours = sorted(i for i in imports if not i.startswith("from ."))
    local = sorted(i for i in imports if i.startswith("from ."))
    head = ["# Generated by tools/gen_stubs.py; do not edit by hand."]
    for group in (std, ours, local):
        head += [*group, ""] if group else []
    path = ROOT.joinpath(*modname.split("."))
    path = path / "__init__.pyi" if hasattr(mod, "__path__") else path.with_suffix(".pyi")
    path.write_text("\n".join([*head, text]) + "\n")


def numpy_names(modname):
    """NumPy's public names in the module that numers maps to ``modname``, less those numers has."""
    np_mod = importlib.import_module("numpy" + modname.removeprefix("numers"))
    ours = set(dir(importlib.import_module(modname)))
    return sorted(n for n in dir(np_mod) if not n.startswith("_") and n not in ours)


def write_missing():
    def names(m):
        return textwrap.fill(", ".join(map(repr, numpy_names(m))), 116, initial_indent=" " * 8,
                             subsequent_indent=" " * 8)

    body = "\n".join(f"    {m!r}: frozenset({{\n{names(m)},\n    }})," for m in MISSING)
    (ROOT / "numers" / "_missing.py").write_text(f'''"""The ``AttributeError`` for a name a numers module lacks.

Generated by tools/gen_stubs.py from NumPy {numpy.__version__}: the public names of NumPy that numers does not have.
"""

NUMPY = {{
{body}
}}


def missing(module, name):
    """``not implemented yet`` for a name of NumPy, the usual message for any other."""
    if name in NUMPY.get(module, ()):
        return AttributeError(f"{{module}}.{{name}} is not implemented yet")
    return AttributeError(f"module {{module!r}} has no attribute {{name!r}}")
''')


if __name__ == "__main__":
    write_missing()
    for m in MODULES:
        module_stub(m)
    (ROOT / "numers" / "py.typed").touch()
    print(len(MODULES), "stubs written")
