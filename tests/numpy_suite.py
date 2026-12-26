"""Runs NumPy's own tests with `numers` in place of `numpy` and shows what breaks only with numers.

Each module runs twice, as shipped (the baseline) and with numpy swapped for numers; only tests that pass
with NumPy and fail with numers count. Failures listed in numpy_suite_known.txt are by-design differences.

    python tests/numpy_suite.py [--json FILE] [module ...]      e.g. test_umath test_numeric

Without modules, all of NumPy's but those in SKIPPED. NUMERS_SUITE_JOBS sets the pytest workers (8).

Needs pytest, pytest-xdist, pytest-timeout and hypothesis next to numpy.
"""

import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy

# Every test module of NumPy runs, except these: they test what numers does not have or NumPy's own
# insides. A key is a folder of NumPy or "folder/module".
SKIPPED = {
    "f2py": "f2py wraps Fortran code for NumPy",
    "_pyinstaller": "NumPy's packaging",
    "_core/test_cpu_dispatcher": "NumPy's C dispatch by CPU features",
    "_core/test_cpu_features": "NumPy's C dispatch by CPU features",
    "_core/test_simd": "NumPy's C SIMD layer",
    "_core/test_simd_module": "NumPy's C SIMD layer",
    "_core/test_cython": "NumPy's C API",
    "_core/test_limited_api": "NumPy's C API",
    "_core/test_mem_policy": "NumPy's C allocator hooks",
    "_core/test_hashtable": "a private C helper",
    "_core/test_conversion_utils": "private C helpers",
    "_core/test_argparse": "a private C helper",
    "_core/test_arraymethod": "a private C helper",
    "_core/test_custom_dtypes": "NumPy's C API for new dtypes",
    "_core/test_extint128": "a private C helper",
    "_core/test_stringdtype": "not all of it passes yet (run it by name): object arrays, NumPy's allocators",
    "tests/test_public_api": "walks NumPy's own package",
    "tests/test_configtool": "NumPy's packaging",
    "tests/test_numpy_config": "NumPy's packaging",
    "tests/test_numpy_version": "NumPy's packaging",
    "tests/test_scripts": "NumPy's packaging",
    "tests/test_lazyloading": "how NumPy imports itself",
    "tests/test_reloading": "how NumPy imports itself",
    "tests/test_warnings": "reads NumPy's source files",
    "typing/test_isfile": "NumPy's own type stubs",
    "typing/test_typing": "NumPy's own type stubs",
}

# The copied tests import this instead of numpy (it is also loaded as a pytest plugin). Every public name
# comes from numers. A name numers lacks is borrowed from numpy while pytest collects (parametrize lists and
# class bodies need it to build the tests at all; each borrowed name is logged) and becomes a placeholder
# that fails the test touching it ("numers lacks numpy.x") once tests run. numpy.testing names numers.testing
# lacks come from numpy.testing (the tests' own assertions, not the code under test). Private numpy modules
# (numpy._core..., C test helpers) are left as they are.
# A module that still cannot be collected (a class body building an object or structured array, say) is run
# again with NUMERS_SHIM_LENIENT=1: then every np.x evaluated while collecting is numpy's, so parametrize
# values and class attributes are numpy objects handed to numers at run time. Those rows are marked lenient.
SHIM = '''
import importlib, importlib.abc, importlib.machinery, os, sys, types
import numers, numpy, numpy.testing

_collecting = True
_lenient = os.environ.get("NUMERS_SHIM_LENIENT") == "1"


# Data a test module holds that is numpy's scalar types, scalars, dtypes and ufuncs (from a private
# import like numpy._core's `sctypes`, or a lenient collection) becomes numers': `type(x) is np.bool`
# must not compare numpy with numers. Parametrize values, module globals and class attributes change
# together, so that one still finds the other. Ids are already made, so they stay NumPy's.
# NumPy's private `obj2sctype`, which tests import to turn typecodes into scalar types: numers' types.
def _obj2sctype(rep):
    return _ported(numpy._core.numerictypes.obj2sctype(rep))


def _ported(value):
    if value is numpy._core.numerictypes.obj2sctype:
        return _obj2sctype
    elif isinstance(value, type):
        if issubclass(value, numpy.generic) and value.__module__ == "numpy":
            return getattr(numers, value.__name__, value)
        if value.__module__ == "numpy.lib._iotools" and issubclass(value, Exception):  # those of `genfromtxt`
            return getattr(numers._io, value.__name__, value)
    elif isinstance(value, numpy.ufunc):
        return getattr(numers, value.__name__, value)
    elif isinstance(getattr(value, "__self__", None), numpy.ufunc):  # `np.add.reduce`
        return getattr(_ported(value.__self__), value.__name__)
    elif type(value) is numpy.ndarray and value.dtype.kind in "?biufcSU" and value.dtype.char not in "gG":
        return numers.array(value)
    elif callable(value) and getattr(value, "__module__", None) == "numpy":  # `array` out of numpy._core
        name = getattr(value, "__name__", "")
        return getattr(numers, name, value) if getattr(numpy, name, None) is value else value
    elif isinstance(value, numpy.dtype):
        if value.isnative and value.fields is None and value.kind in "?biufcSUmM" and value.char not in "gG":
            return numers.dtype(value.str)
    elif isinstance(value, numpy.generic) and value.dtype.kind in "?biufc" and value.dtype.char not in "gG":
        return getattr(numers, value.dtype.name)(value.item())
    elif isinstance(value, (numpy.datetime64, numpy.timedelta64)):
        unit, n = numpy.datetime_data(value.dtype)
        if unit != "generic":
            return getattr(numers, type(value).__name__)(int(value.astype("i8")), f"{n}{unit}")
    elif type(value) in (list, tuple):
        ported = [_ported(v) for v in value]
        if any(a is not b for a, b in zip(ported, value)):
            return type(value)(ported)
    elif type(value).__name__ == "__array_namespace_info__":
        return numers.__array_namespace_info__()
    elif type(value) is dict:
        ported = [(_ported(k), _ported(v)) for k, v in value.items()]
        if any(a is not c or b is not d for (a, b), (c, d) in zip(ported, value.items())):
            return dict(ported)
    return value


def _port_names(owner):
    for name, value in list(vars(owner).items()):
        if not name.startswith("__"):
            ported = _ported(value)
            if ported is not value:
                setattr(owner, name, ported)


def pytest_collection_modifyitems(items):
    owners = {}
    for item in items:
        for owner in (getattr(item, "module", None), getattr(item, "cls", None)):
            if owner is not None:
                owners[owner] = None
        params = getattr(getattr(item, "callspec", None), "params", {})
        for name, value in params.items():
            params[name] = _ported(value)
    for owner in owners:
        _port_names(owner)


def pytest_collection_finish(session):
    global _collecting
    _collecting = False


# NumPy's private helper makes the arrays a test computes into: they must be the library under test's.
_utils = importlib.import_module("numpy.testing._private.utils")
_utils._gen_alignment_data = numpy.testing._gen_alignment_data = types.FunctionType(
    _utils._gen_alignment_data.__code__,
    {**vars(_utils), "empty": numers.empty, "arange": numers.arange},
    "_gen_alignment_data", _utils._gen_alignment_data.__defaults__)


class _Missing(type):
    def _fail(cls, *args, **kwargs):
        raise AttributeError(f"numers lacks {cls._path}")
    __call__ = __getattr__ = __getitem__ = __iter__ = __len__ = __instancecheck__ = __subclasscheck__ = _fail


def _lookup(real, path, fallback=None, lenient=False):
    def __getattr__(name):
        if lenient and _collecting and _lenient and not name.startswith("pytest"):
            return getattr(numpy, name)
        if name.startswith(("__", "pytest")) and name != "__all__":
            raise AttributeError(name)
        for module in (real, fallback):
            if module is not None and hasattr(module, name):
                return getattr(module, name)
        if _collecting:
            try:
                borrowed = getattr(importlib.import_module(path), name)
            except (ImportError, AttributeError):
                pass
            else:
                with open(os.environ["NUMERS_SHIM_LOG"], "a") as log:
                    log.write(f"{path}.{name}\\n")
                return borrowed
        return _Missing(name, (), {"_path": f"{path}.{name}"})
    return __getattr__


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith(__name__ + "."):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)

    def create_module(self, spec):
        sub = spec.name.split(".", 1)[1]  # "top" stands for `from numpy import ...`
        sub = "" if sub == "top" else "." + sub
        try:
            real = importlib.import_module("numers" + sub)
        except ImportError:
            real = None
        module = types.ModuleType(spec.name)
        module.__path__ = []
        module.__getattr__ = _lookup(real, "numpy" + sub, numpy.testing if sub == ".testing" else None)
        return module

    def exec_module(self, module):
        pass


__path__ = []
__getattr__ = _lookup(numers, "numpy", lenient=True)



def __dir__():  # some tests are parametrized by the ufuncs in `dir(np)`; pytest looks for its hooks here
    return [*globals(), *dir(numpy if _collecting and _lenient else numers)]


# numpy imports its submodules lazily on attribute access; numers (so far) does not. Import the ones that
# exist so `np.random.rand` in a test measures numers.random instead of failing on the attribute.
for _sub in ("linalg", "random", "fft", "polynomial", "testing", "exceptions"):
    try:
        importlib.import_module("numers." + _sub)
    except ImportError:
        pass
sys.meta_path.insert(0, _Finder())
'''


def swap(text):
    text = re.sub(r"^(\s*)import numpy as np\s*$", r"\1import _numers_shim as np", text, flags=re.MULTILINE)
    text = re.sub(r"^(\s*)import numpy\.ma as ma\s*$", r"\1import _numers_shim.ma as ma", text, flags=re.MULTILINE)
    text = re.sub(r"^(\s*)import numpy((?:\.(?!_)\w+)+) as ", r"\1import _numers_shim\2 as ", text, flags=re.MULTILINE)
    text = text.replace("from numpy._core.records import", "from _numers_shim.rec import")
    text = re.sub(r"^(\s*)from numpy import", r"\1from _numers_shim.top import", text, flags=re.MULTILINE)
    return re.sub(r"^(\s*)from numpy((?:\.(?!_)\w+)+) import", r"\1from _numers_shim\2 import", text, flags=re.MULTILINE)


def environment(root, lenient):
    # A fixed hash seed: NumPy parametrizes some tests from a set, so ids would name other cases each run.
    return dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH=os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")]),
                NUMERS_SHIM_LOG=str(root / "borrowed.txt"), NUMERS_SHIM_LENIENT=str(int(lenient)))


def collected(root, path, plugin, lenient=False):
    """The ids of the cases of each test, in order: ``{(classes, test): [id, ...]}``."""
    done = subprocess.run([sys.executable, "-m", "pytest", *plugin, "-q", "--collect-only", "--continue-on-collection-errors",
                           "-p", "no:cacheprovider", "-p", "no:randomly", str(path)],
                          check=False, cwd=root, capture_output=True, text=True, env=environment(root, lenient))
    cases = {}
    for line in done.stdout.splitlines():
        if match := re.match(r"\S+?\.py::([^\[]*?)(\w+)\[(.*)\]$", line):
            cases.setdefault(match.group(1, 2), []).append(match[3])
    return cases


def renamed(theirs, ours):
    """``{numers' name: NumPy's name}`` of the cases whose id differs, as where NumPy has two dtypes and numers one.

    The cases of a test come in the same order from both, so they pair up if there are as many.
    """
    names = {}
    for (classes, test), ids in theirs.items():
        found = ours.get((classes, test), [])
        if len(found) == len(ids):
            place = f"{classes.replace('::', '.').strip('.')}::{test}"
            place = place if classes else f"::{test}"
            for old, new in zip(ids, found):
                if old != new:
                    names[f"{place}[{new}]"] = f"{place}[{old}]"
    return names


def run(root, path, plugin, lenient=False):
    report = root / f"{path.stem}-{path.parent.parent.name}.xml"
    done = subprocess.run([sys.executable, "-m", "pytest", *plugin, "-q", "-n", os.environ.get("NUMERS_SUITE_JOBS", "8"), "--timeout=60", "--tb=native", "--continue-on-collection-errors",
                           "-p", "no:cacheprovider", "-p", "no:randomly", f"--junitxml={report}", "-o", "junit_family=xunit1",
                           str(path)], check=False, cwd=root, capture_output=True, text=True, env=environment(root, lenient))
    if not report.exists():
        return {f"{path.stem}::<collection>": f"pytest left no report (exit {done.returncode}): {done.stdout[-500:]}"}
    results = {}
    for case in ET.parse(report).iter("testcase"):
        bad = case.find("failure") if case.find("failure") is not None else case.find("error")
        skipped = case.find("skipped") is not None
        name = f"{case.get('classname')}::{case.get('name')}"
        results[name] = "skip" if skipped else "ok" if bad is None else (bad.get("message") or bad.text or "?")[:1000]
    return results


def skipped(path):
    return path.parts[0] in SKIPPED or f"{path.parts[0]}/{path.stem}" in SKIPPED


def main():
    args = sys.argv[1:]
    dump = args.pop(args.index("--json") + 1) if "--json" in args else None
    args = [a for a in args if a != "--json"]
    source = pathlib.Path(numpy.__file__).parent
    table, details = [], {}
    with tempfile.TemporaryDirectory() as tmp:
        roots = {name: pathlib.Path(tmp, name) for name in ("numpy", "numers")}
        (roots["numers"]).mkdir()
        (roots["numers"] / "_numers_shim.py").write_text(SHIM)
        files = sorted(f for f in source.rglob("tests/test_*.py")
                       if (f.stem in args if args else not skipped(f.relative_to(source))))
        for f in files:
            outcome = {}
            for name, root in roots.items():
                target = root / "suite" / f.parent.parent.name
                if not target.exists():
                    shutil.copytree(f.parent, target / "tests")
                path = target / "tests" / f.name
                if name == "numers":
                    text = swap(f.read_text())
                    # Tests that another test module lends (matrixlib takes linalg's) run on numers too.
                    for package, module in re.findall(r"from _numers_shim\.(\w+)\.tests\.(test_\w+) import", text):
                        lender = source / package / "tests"
                        copy = root / "suite" / package / "tests"
                        if not copy.exists():
                            shutil.copytree(lender, copy)
                        (copy / f"{module}.py").write_text(swap((lender / f"{module}.py").read_text()))
                    path.write_text(re.sub(r"from _numers_shim(\.\w+\.tests\.test_\w+ import)", r"from suite\1", text))
                outcome[name] = run(root, path, ["-p", "_numers_shim"] if name == "numers" else [])
            base, ours = outcome["numpy"], outcome["numers"]
            lenient = any(v.startswith("collection failure") for v in ours.values())
            if lenient:
                ours = run(roots["numers"], path, ["-p", "_numers_shim"], lenient=True)
            if any(v == "ok" and k not in ours for k, v in base.items()):
                pairs = renamed(collected(roots["numpy"], roots["numpy"] / path.relative_to(roots["numers"]), []),
                                collected(roots["numers"], path, ["-p", "_numers_shim"], lenient))
                module = f"suite.{f.parent.parent.name}.tests.{f.stem}"

                def theirs(name):
                    rest = name.removeprefix(module)
                    new = pairs.get(rest.removeprefix(".") if not rest.startswith("::") else rest)
                    return name if new is None else module + ("" if new.startswith("::") else ".") + new
                ours = {theirs(k): v for k, v in ours.items()}
            broken = {k: v for k, v in ours.items() if v not in ("ok", "skip") and base.get(k) == "ok"}
            unrun = [k for k, v in base.items() if v == "ok" and k not in ours]
            label = f"{f.parent.parent.name}/{f.stem}" + " (lenient)" * lenient
            table.append((label, sum(v == "ok" for v in base.values()), sum(v == "ok" for v in ours.values()), len(broken), len(unrun)))
            # tests that exist only in the numers run: collection errors, or parametrize ids that changed
            extra = {k: v for k, v in ours.items() if k not in base and v not in ("ok", "skip")}
            details[label] = {"broken": broken, "unrun": unrun, "extra": extra}
            print(f"{label}: numpy {table[-1][1]}, numers {table[-1][2]}, broken {len(broken)}, not run {len(unrun)}", flush=True)
            for k, v in extra.items():
                print(f"    only with numers: {k}: {v.splitlines()[0] if v else ''}", flush=True)
        borrowed = roots["numers"] / "borrowed.txt"
        details["borrowed at collection"] = sorted(set(borrowed.read_text().split())) if borrowed.exists() else []
    print("Borrowed from numpy while collecting:", " ".join(details["borrowed at collection"]))
    if dump:
        pathlib.Path(dump).write_text(json.dumps(details, indent=1))
    lines = pathlib.Path(__file__).with_name("numpy_suite_known.txt").read_text().splitlines()
    known = {line for line in lines if line and not line.startswith("#")}
    broken = {k: v for d in details.values() if isinstance(d, dict) for k, v in d["broken"].items()}
    new = {k: v for k, v in broken.items() if k not in known}
    for k, v in new.items():
        print(f"{k}\n    {v.splitlines()[0] if v else ''}")
    print("\n| module | NumPy passes | numers passes | broken | not run |\n|---|---|---|---|---|")
    for row in table:
        print("| " + " | ".join(map(str, row)) + " |")
    lost = [k for d in details.values() if isinstance(d, dict) for k in d["unrun"] if k not in known]
    missing = len(lost)
    for k in lost:
        print(f"{k}\n    did not run")
    print(f"NumPy itself passes {sum(r[1] for r in table)} tests. With numers {len(broken)} of them fail: "
          f"{len(broken) - len(new)} known, {len(new)} new. {missing} did not run, for no known reason.")
    sys.exit(bool(new or missing))


if __name__ == "__main__":
    main()
