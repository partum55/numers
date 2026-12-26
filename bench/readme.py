"""The benchmark behind the README: numers against NumPy over every public function they share, saved as JSON.

    uv venv && source .venv/bin/activate
    uv pip install maturin numpy
    maturin develop --release
    python bench/readme.py                       three full runs, keeps the median one in bench/results.json
    python bench/readme.py --runs 1 --quick      one run, fewer sizes and repeats, for a first look
    python bench/readme.py --one-thread          numers and NumPy's BLAS on one thread each
    python bench/readme.py --runs 1 sort unique  only cases whose name has one of these words
    python bench/charts.py                       charts and bench/results.md from bench/results.json

What is timed is in bench/cases.py, with the list of what is not and why. Every number is a median of repeated
runs after a warm-up, numers and NumPy taking turns on the same data: numers gets ``numers.asarray`` of NumPy's
array, a view of the same memory, so neither gets a warm cache the other did not. Each result is first checked
against NumPy, on separate copies of the inputs; a case whose result differs, or that raises in numers, is not
timed and is listed under "mismatches" instead. A speedup above 1 means numers is faster; below 1, slower.

A full run takes most of an hour. With --runs 3 each run is a fresh process, and the run whose geometric-mean
speedup is the median of the three is kept, so that one noisy run does not decide the numbers.
"""

import argparse
import importlib.metadata
import json
import math
import numbers
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import warnings
import zlib

HERE = pathlib.Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--quick", action="store_true", help="three sizes, fewer repeats")
parser.add_argument("--one-thread", action="store_true", help="numers and NumPy's BLAS on one thread each")
parser.add_argument("--runs", type=int, default=3, help="full runs, each in a fresh process; the median one is kept")
parser.add_argument("--out", default=str(HERE / "results.json"))
parser.add_argument("only", nargs="*", help="run only cases whose name contains one of these words")
args = parser.parse_args()

if args.one_thread:  # before NumPy is imported, or the BLAS has already started its threads
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMERS_NUM_THREADS"):
        os.environ[var] = "1"

import numers
import numpy

sys.path.insert(0, str(HERE))
import cases

BUDGET = 0.15 if args.quick else 0.4  # seconds per measurement, both libraries together
MIN_SAMPLE = 0.002  # a sample loops a fast call until it takes this long, so the clock's resolution does not count
MIN_COUNT, MAX_COUNT = 5, 31


# ---------------------------------------------------------------- checking a result against NumPy
def plain(v):
    """numers' results and their parts as NumPy or Python values."""
    if isinstance(v, numers.Array):
        return numpy.asarray(v)
    if isinstance(v, numers.generic):  # a numers scalar: through a 0-d array, which carries its dtype
        return numpy.asarray(numers.asarray(v))
    return v


def items(v):
    try:
        return list(v)
    except TypeError:
        return None


def compare(x, y, rtol, atol, absolute=False):
    """None if numers' ``y`` matches NumPy's ``x``, else why not."""
    y = plain(y)
    if isinstance(x, (bytes, str)) or x is None:
        return None if x == y else f"{type(x).__name__} differs"
    if isinstance(x, (tuple, list)) and not (x and isinstance(x, list) and isinstance(x[0], numbers.Number)):
        ys = items(y)
        if ys is None or len(ys) != len(x):
            return f"{len(x)} parts in NumPy, {'none' if ys is None else len(ys)} in numers"
        for i, (p, q) in enumerate(zip(x, ys)):
            if (why := compare(p, q, rtol, atol, absolute)) is not None:
                return f"part {i}: {why}"
        return None
    X, Y = numpy.asarray(x), numpy.asarray(y)
    if X.shape != Y.shape:
        return f"shape {X.shape} in NumPy, {Y.shape} in numers"
    if X.dtype != Y.dtype:
        return f"dtype {X.dtype} in NumPy, {Y.dtype} in numers"
    if X.dtype.kind in "fc":
        if X.dtype.itemsize <= 4 or X.dtype == numpy.complex64:
            rtol, atol = max(rtol, 1e-5), max(atol, 1e-6)
        if absolute:
            X, Y = numpy.abs(X), numpy.abs(Y)
        ok = numpy.isclose(X, Y, rtol=rtol, atol=atol, equal_nan=True)
        if not ok.all():
            i = numpy.flatnonzero(~ok.ravel())[0]
            return f"{(~ok).sum()} of {ok.size} values differ, first at {i}: {X.ravel()[i]!r} vs {Y.ravel()[i]!r}"
        return None
    if X.dtype.kind == "O":
        return None if all(p == q for p, q in zip(X.ravel(), Y.ravel())) else "object values differ"
    if not numpy.array_equal(X, Y):
        i = numpy.flatnonzero((X != Y).ravel())[0]
        return f"{(X != Y).sum()} of {X.size} values differ, first at {i}: {X.ravel()[i]!r} vs {Y.ravel()[i]!r}"
    return None


def eig_order(w):
    w = numpy.asarray(w)
    return numpy.lexsort((w.imag.round(8), w.real.round(8)))


def check(kind, x, y):
    if kind in ("close", "random", "pairs"):
        return compare(x, y, 1e-9, 1e-12)
    if kind == "linalg":
        return compare(x, y, 1e-7, 1e-9)
    if kind == "shape":  # empty arrays: what is in them is undefined
        Y = numpy.asarray(plain(y))
        return None if (x.shape, x.dtype) == (Y.shape, Y.dtype) else f"{x.shape} {x.dtype} vs {Y.shape} {Y.dtype}"
    if kind == "sign":  # eigh, qr, svd: each vector is defined up to its sign
        return compare(x, y, 1e-7, 1e-9, absolute=True)
    if kind in ("eig", "eigvals"):
        w, v = (x, None) if kind == "eigvals" else (x[0], x[1])
        ys = [plain(p) for p in items(y)] if kind == "eig" else [plain(y)]
        wy = ys[0]
        ox, oy = eig_order(w), eig_order(wy)
        if (why := compare(numpy.asarray(w)[ox], numpy.asarray(wy)[oy], 1e-7, 1e-9)) is not None:
            return "eigenvalues: " + why
        if kind == "eig":  # unit vectors, defined up to a complex factor of modulus 1
            return compare(numpy.asarray(v)[:, ox], numpy.asarray(ys[1])[:, oy], 1e-6, 1e-8, absolute=True)
        return None
    if kind == "float128":  # 80 bits in NumPy on x86, 128 in numers: compared as float64
        if x.dtype == numpy.longdouble:
            y = numers.asarray(y)
            if str(y.dtype) != "float128":
                return f"dtype {x.dtype} in NumPy, {y.dtype} in numers"
            x, y = x.astype("f8"), y.astype("float64")
        return compare(x, y, 1e-14, 1e-16)
    if kind == "partition":  # only the k-th element has a fixed place; the rest only its side of it
        k = len(x) // 2
        y = numpy.asarray(plain(y))
        if (why := compare(x[k], y[k], 0, 0)) is not None:
            return f"k-th element: {why}"
        return compare(numpy.sort(x), numpy.sort(y), 0, 0)
    if kind == "path":  # einsum_path: the contraction order; the printed report is not compared
        return compare(x[0], items(y)[0], 0, 0)
    if kind == "state":  # default_rng: the same stream
        return compare(x.random(5), y.random(5), 0, 0)
    raise ValueError(kind)


# ---------------------------------------------------------------- timing
def sample(f, loops):
    start = time.perf_counter()
    for _ in range(loops):
        f()
    return (time.perf_counter() - start) / loops


def measure(f_np, f_nr):
    """Median seconds per call for NumPy and for numers, with the quartiles."""
    single = max(sample(f_np, 1), sample(f_nr, 1), 1e-7)  # warm-up: page faults, caches, lazy imports
    if single < 0.05:
        for _ in range(2):
            f_np(), f_nr()
        single = max(sample(f_np, 1), sample(f_nr, 1), 1e-7)
    loops = max(1, int(MIN_SAMPLE / single))
    count = min(MAX_COUNT, max(MIN_COUNT, int(BUDGET / (2 * single * loops))))
    times = {"numpy": [], "numers": []}
    for i in range(count):  # take turns, so drift in clock speed hits both
        order = [("numpy", f_np), ("numers", f_nr)] if i % 2 == 0 else [("numers", f_nr), ("numpy", f_np)]
        for name, f in order:
            times[name].append(sample(f, loops))
    out = {}
    for name, ts in times.items():
        q = statistics.quantiles(ts, n=4)
        out[name] = {"median": statistics.median(ts), "q1": q[0], "q3": q[2], "samples": len(ts), "loops": loops}
    return out


def to_numers(x):
    return numers.asarray(x) if isinstance(x, numpy.ndarray) else x


def copy(x):
    return x.copy() if isinstance(x, numpy.ndarray) else x


def machine():
    def cpu():
        try:
            return next(line.split(": ")[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
        except (OSError, StopIteration):
            return platform.processor() or platform.machine()

    def ram():
        try:
            kb = next(int(line.split()[1]) for line in pathlib.Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemTotal"))
            return f"{kb / 2**20:.0f} GiB"
        except (OSError, StopIteration):
            return None

    def run(*command):
        try:
            return subprocess.run(command, check=False, capture_output=True, text=True, timeout=10, cwd=HERE).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            return None

    def simd():
        flags = pathlib.Path("/proc/cpuinfo").read_text() if os.path.exists("/proc/cpuinfo") else ""
        return "AVX-512" if " avx512f" in flags else "AVX2" if " avx2" in flags else "baseline"

    blas = numpy.show_config("dicts")["Build Dependencies"]["blas"]
    return {
        "cpu": cpu(),
        "logical_cpus": os.cpu_count(),
        "simd": simd(),
        "ram": ram(),
        "os": platform.platform(),
        "virtual_machine": " hypervisor" in open("/proc/cpuinfo").read() if os.path.exists("/proc/cpuinfo") else None,
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "numpy_blas": f"{blas.get('name')} {blas.get('version')}",
        "numpy_blas_threads": "1" if args.one_thread else "default",
        "numers": importlib.metadata.version("numers"),
        "numers_threads": int(os.environ.get("NUMERS_NUM_THREADS") or os.cpu_count() or 1),
        "rustc": run("rustc", "--version"),
        "build": "maturin develop --release",
        "load_before": os.getloadavg()[0] if hasattr(os, "getloadavg") else None,
        "date": time.strftime("%Y-%m-%d"),
    }


def wanted(name):
    return not args.only or any(w in name for w in args.only)


def sizes(c):
    s = c.sizes
    if args.quick:
        s = [n for n in s if n in (100, 10_000, 1_000_000, 1_024, 99_856, 1)] or s[:1]
    return s


def one_run(out_path):
    warnings.simplefilter("ignore")
    numpy.seterr(all="ignore")
    numers.seterr(all="ignore")
    cases.register_ufuncs(numers)
    cover = cases.coverage(numers)
    info = machine()
    print(", ".join(f"{k}: {v}" for k, v in info.items()), flush=True)
    if cover["missing"]:
        print("Not timed and not listed as skipped:", ", ".join(cover["missing"]), flush=True)
    results = {"machine": info, "results": [], "mismatches": [], "harness_errors": [],
               "aliases": cover["aliases"], "skipped": cover["skipped"], "not_covered": cover["missing"],
               "notes": {c.name: c.note for c in cases.CASES if c.note}}
    started = time.time()
    for c in cases.CASES:
        if not wanted(c.name):
            continue
        row = []
        for n in sizes(c):
            seed = zlib.crc32(f"{c.name}|{n}".encode())

            def inputs(lib):
                if c.per_lib:
                    return c.per_lib(lib, n)
                base = c.make(numpy.random.default_rng(seed), n)
                return base if lib is numpy else [to_numers(x) for x in base]

            # the check, on separate copies, so that calls which write into their input are checked too
            try:
                np_in = inputs(numpy) if c.per_lib else [copy(x) for x in c.make(numpy.random.default_rng(seed), n)]
                if c.reset:
                    c.reset(numpy)
                expected = c.fn(numpy, *np_in)
            except Exception as e:  # the case itself is wrong: a bug in cases.py, not in numers
                results["harness_errors"].append({"case": c.name, "size": n, "error": f"{type(e).__name__}: {e}"})
                row.append("  bad")
                continue
            try:
                nr_in = inputs(numers) if c.per_lib else [to_numers(copy(x)) for x in c.make(numpy.random.default_rng(seed), n)]
                if c.reset:
                    c.reset(numers)
                got = c.fn(numers, *nr_in)
                why = check(c.check, expected, got)
            except Exception as e:
                why = f"raises {type(e).__name__}: {str(e)[:200]}"
            if why is not None:
                results["mismatches"].append({"case": c.name, "group": c.group, "size": n, "why": why})
                row.append(" differs")
                continue
            del np_in, nr_in, expected, got
            # the timing, on the same memory
            np_in, nr_in = inputs(numpy), None
            nr_in = inputs(numers) if c.per_lib else [to_numers(x) for x in np_in]
            t = measure(lambda: c.fn(numpy, *np_in), lambda: c.fn(numers, *nr_in))  # noqa: F821 (deleted below)
            results["results"].append({"case": c.name, "group": c.group, "size": n, **t})
            row.append(f"{t['numpy']['median'] / t['numers']['median']:7.2f}x")
            del np_in, nr_in
        print(f"{c.name[:44]:44}" + " ".join(row), flush=True)
    results["machine"]["seconds"] = round(time.time() - started)
    results["machine"]["load_after"] = os.getloadavg()[0] if hasattr(os, "getloadavg") else None
    pathlib.Path(out_path).write_text(json.dumps(results, indent=0) + "\n")
    print(f"Saved to {out_path}: {len(results['results'])} timings, {len(results['mismatches'])} mismatches.", flush=True)


def geomean(run):
    # float128 is left out: numers computes more bits than NumPy, so its cases are not the same work.
    rows = [r for r in run["results"] if r["group"] != cases.F128] or run["results"]
    xs = [r["numpy"]["median"] / r["numers"]["median"] for r in rows]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")


def main():
    if args.runs <= 1:
        return one_run(args.out)
    runs = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(args.runs):
            path = pathlib.Path(tmp) / f"run{i}.json"
            command = [sys.executable, __file__, "--runs", "1", "--out", str(path)]
            command += ["--quick"] * args.quick + ["--one-thread"] * args.one_thread + args.only
            print(f"\n=== run {i + 1} of {args.runs} ===", flush=True)
            subprocess.run(command, check=True)
            runs.append(json.loads(path.read_text()))
    scores = [geomean(r) for r in runs]
    kept = sorted(range(len(runs)), key=scores.__getitem__)[len(runs) // 2]
    out = runs[kept]
    out["runs"] = [{"geomean_speedup": round(s, 4), "seconds": r["machine"]["seconds"], "kept": i == kept}
                   for i, (s, r) in enumerate(zip(scores, runs))]
    pathlib.Path(args.out).write_text(json.dumps(out, indent=0) + "\n")
    print(f"\nGeometric-mean speedups of the runs: {', '.join(f'{s:.3f}' for s in scores)}; kept run {kept + 1}.")
    print(f"Saved to {args.out}. Charts and tables: python bench/charts.py")


if __name__ == "__main__":
    sys.exit(main())
