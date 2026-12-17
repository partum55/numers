"""Runs NumPy's own tests with `numers` in place of `numpy` and shows what breaks only with numers.

Each module runs twice, as shipped (the baseline) and with numpy swapped for numers; only tests that pass
with NumPy and fail with numers count. Failures listed in numpy_suite_known.txt are by-design differences.

    python tests/numpy_suite.py [--json FILE] [module ...]      e.g. test_umath test_numeric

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

MODULES = ["test_numeric", "test_umath", "test_ufunc", "test_multiarray", "test_indexing", "test_shape_base",
           "test_function_base", "test_einsum", "test_nep50_promotions", "test_item_selection", "test_errstate",
           "test_array_coercion", "test_half", "test_scalarmath", "test_linalg", "test_twodim_base", "test_index_tricks",
           "test_random", "test_generator_mt19937", "test_pocketfft"]

# The copied tests import this instead of numpy. Every public name comes from numers; a name numers lacks
# becomes a placeholder that fails only the tests touching it ("numers lacks numpy.x"), so one missing name
# does not stop a whole module from being collected. numpy.testing names numers.testing lacks come from
# numpy.testing (the tests' own assertions, not the code under test). Private numpy modules (numpy._core...,
# C test helpers) are left as they are.
SHIM = '''
import importlib, importlib.abc, importlib.machinery, sys, types
import numers, numpy.testing


class _Missing(type):
    def _fail(cls, *args, **kwargs):
        raise AttributeError(f"numers lacks {cls._path}")
    __call__ = __getattr__ = __getitem__ = __iter__ = __len__ = __instancecheck__ = __subclasscheck__ = _fail


def _lookup(real, path, fallback=None):
    def __getattr__(name):
        if name.startswith("__"):
            raise AttributeError(name)
        for module in (real, fallback):
            if module is not None and hasattr(module, name):
                return getattr(module, name)
        return _Missing(name, (), {"_path": f"{path}.{name}"})
    return __getattr__


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith(__name__ + "."):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)

    def create_module(self, spec):
        sub = spec.name.split(".", 1)[1]
        try:
            real = importlib.import_module("numers." + sub)
        except ImportError:
            real = None
        module = types.ModuleType(spec.name)
        module.__path__ = []
        module.__getattr__ = _lookup(real, "numpy." + sub, numpy.testing if sub == "testing" else None)
        return module

    def exec_module(self, module):
        pass


__path__ = []
__getattr__ = _lookup(numers, "numpy")
sys.meta_path.insert(0, _Finder())
'''


def swap(text):
    text = re.sub(r"^(\s*)import numpy as np\s*$", r"\1import _numers_shim as np", text, flags=re.M)
    return re.sub(r"^(\s*)from numpy((?:\.(?!_)\w+)*) import", r"\1from _numers_shim\2 import", text, flags=re.M)


def run(root, path):
    report = root / f"{path.stem}-{path.parent.parent.name}.xml"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")]))
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-n", "8", "--timeout=120", "--continue-on-collection-errors",
                           "-p", "no:cacheprovider", "-p", "no:randomly", f"--junitxml={report}", "-o", "junit_family=xunit1",
                           str(path)], cwd=root, capture_output=True, text=True, env=env)
    if not report.exists():
        return {f"{path.stem}::<collection>": f"pytest left no report (exit {done.returncode}): {done.stdout[-500:]}"}
    results = {}
    for case in ET.parse(report).iter("testcase"):
        bad = case.find("failure") if case.find("failure") is not None else case.find("error")
        skipped = case.find("skipped") is not None
        name = f"{case.get('classname')}::{case.get('name')}"
        results[name] = "skip" if skipped else "ok" if bad is None else (bad.get("message") or bad.text or "?")[:1000]
    return results


def main():
    args = sys.argv[1:]
    dump = args.pop(args.index("--json") + 1) if "--json" in args else None
    args = [a for a in args if a != "--json"]
    wanted = args or MODULES
    source = pathlib.Path(numpy.__file__).parent
    table, details = [], {}
    with tempfile.TemporaryDirectory() as tmp:
        roots = {name: pathlib.Path(tmp, name) for name in ("numpy", "numers")}
        (roots["numers"]).mkdir()
        (roots["numers"] / "_numers_shim.py").write_text(SHIM)
        files = sorted(f for f in source.rglob("tests/test_*.py") if f.stem in wanted and "matrixlib" not in f.parts)
        for f in files:
            outcome = {}
            for name, root in roots.items():
                target = root / "suite" / f.parent.parent.name
                if not target.exists():
                    shutil.copytree(f.parent, target / "tests")
                path = target / "tests" / f.name
                if name == "numers":
                    path.write_text(swap(f.read_text()))
                outcome[name] = run(root, path)
            base, ours = outcome["numpy"], outcome["numers"]
            broken = {k: v for k, v in ours.items() if v not in ("ok", "skip") and base.get(k) == "ok"}
            unrun = [k for k, v in base.items() if v == "ok" and k not in ours]
            label = f"{f.parent.parent.name}/{f.stem}"
            table.append((label, sum(v == "ok" for v in base.values()), sum(v == "ok" for v in ours.values()), len(broken), len(unrun)))
            # tests that exist only in the numers run: collection errors, or parametrize ids that changed
            extra = {k: v for k, v in ours.items() if k not in base and v not in ("ok", "skip")}
            details[label] = {"broken": broken, "unrun": unrun, "extra": extra}
            print(f"{label}: numpy {table[-1][1]}, numers {table[-1][2]}, broken {len(broken)}, not run {len(unrun)}", flush=True)
            for k, v in extra.items():
                print(f"    only with numers: {k}: {v.splitlines()[0] if v else ''}", flush=True)
    if dump:
        pathlib.Path(dump).write_text(json.dumps(details, indent=1))
    lines = pathlib.Path(__file__).with_name("numpy_suite_known.txt").read_text().splitlines()
    known = {line for line in lines if line and not line.startswith("#")}
    broken = {k: v for d in details.values() for k, v in d["broken"].items()}
    new = {k: v for k, v in broken.items() if k not in known}
    for k, v in new.items():
        print(f"{k}\n    {v.splitlines()[0] if v else ''}")
    print("\n| module | NumPy passes | numers passes | broken | not run |\n|---|---|---|---|---|")
    for row in table:
        print("| " + " | ".join(map(str, row)) + " |")
    missing = sum(len(d["unrun"]) for d in details.values())
    print(f"NumPy itself passes {sum(r[1] for r in table)} tests. With numers {len(broken)} of them fail: "
          f"{len(broken) - len(new)} known, {len(new)} new. {missing} did not run.")
    sys.exit(bool(new or missing))


if __name__ == "__main__":
    main()
