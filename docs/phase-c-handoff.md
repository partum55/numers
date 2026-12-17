# Phase C handoff: the numers Python library on the v2 core

You turn `numers` into a NumPy 2.x replacement for Python, on top of the frozen `numers.Array`
skeleton. Branch from `v2/clean-core`; work in your own worktree; commit per domain; never push.

## Architecture (non-negotiable)
- **All logic lives in `crates/numers`** (a first-class Rust library, used directly by Rust users).
  `crates/numers-py` is only the road to Python: convert arguments, call ONE core function inside
  `error::guard`, wrap the result. If NumPy semantics are missing in core (a parameter, a rule, an
  error), add them to core with a Rust test and a rustdoc example; never reimplement them in the py
  layer or in Python.
- **No NumPy.** No `numpy` crate; no `import numpy` in `python/numers` except lazily inside
  interop methods. Unported names raise `AttributeError` (module `__getattr__`); there is no
  fallback to NumPy, ever.
- **`unsafe` only in `crates/numers-py/src/ffi.rs`.** Every other file keeps `#![forbid(unsafe_code)]`.
- **One dtype mapping file**: `crates/numers-py/src/dtype.rs`. Wave C6 (F16, str/bytes, datetime,
  structured, `ma`) lands in core in parallel and is exposed only by extending that file and
  `_scalars.py`. `DType`, `Scalar` and `Error` are `#[non_exhaustive]`: keep wildcard arms.
- **Scalars behave like NumPy's** (`numers.float64` etc. in `python/numers/_scalars.py`): 0-d
  results become numers scalars via `array::result`; `item()`/`tolist()` give Python builtins.
- **NEP 50**: only exact Python `int`/`float`/`complex`/`bool` are weak (`scalar::Operand`).
- Minimal code: no speculative abstractions, no benchmarks, no `numers.ndarray` alias.

## Patterns (read the top of `crates/numers-py/src/array.rs` first)
- Methods: convert args → `guard(py, name, || core_fn(...))` → `PyArray::derived` (views, sets
  `base`) or `result` (new arrays / 0-d → scalar). Worked examples: `sum`, `transpose`.
- Functions: plain Python in `python/numers/__init__.py` (or submodule files) delegating to the
  method, or `#[pyfunction]`s using `convert::to_array` for array-likes. Ufuncs via `array::_ufunc`.
- Group Rust code by domain in new files (`reduce.rs`, `manip.rs`, `linalg.rs`, `fft.rs`,
  `random.rs`, `io.rs`, ...), each `#![forbid(unsafe_code)]`. Size is not a goal: the py layer is as big as
  PyO3 bindings need. The test is what a binding does: argument conversion and result/error mapping
  only; any NumPy semantics in it belong in core.

## Scope, in this order (one commit or more per item)
1. Ufunc objects: `numers.add`, `sin`, ... as callable objects with `out=`, `where=`, `dtype=`,
   `casting=`, `.reduce/.accumulate/.outer/.at/.reduceat` where core has them; `errstate`,
   `seterr/geterr/seterrcall` on core `ErrState`; `set_printoptions/printoptions`.
2. `Array` methods (~70): reductions, `argmax`..., `sort/argsort/partition`, `clip`, `round`,
   `ravel/flatten/squeeze/swapaxes`, `take/put/repeat/choose/compress/nonzero`, `cumsum/cumprod`,
   `dot`, `conj`, `tofile`, `setflags`, `__imatmul__`, `real/imag` setters, `Array(...)` with
   `buffer/strides/offset`.
3. Top-level functions by domain: creation, shape/manip, math/nan*, sort/search/set ops, indexing
   helpers, statistics, complex, polynomial (`numers.polynomial`), `testing`, misc
   (`vectorize`/`frompyfunc`/`apply_along_axis` in Python on `misc::*` building blocks).
4. Submodules: `numers.linalg` (+`LinAlgError`), `numers.fft`, `numers.random` (`Generator`,
   `PCG64`, `SeedSequence`, `default_rng`; legacy `RandomState` only if core has it), I/O
   (`save/load/savez/loadtxt/savetxt/genfromtxt/fromfile/frombuffer`).
5. Interop polish: versioned DLPack capsule (so `np.from_dlpack` is writeable), `__array_ufunc__`
   / `__array_function__` decisions (document in COMPATIBILITY.md), `__array_namespace__` only if cheap.

Known gaps from the skeleton (fix where it belongs, mostly core):
- `int8_array < 300` raises `OverflowError`; NumPy returns the comparison result.
- No overflow warning for int scalar arithmetic.
- `IndexError` text lacks the axis number, because core does not report it.
- `__array_interface__` import applies `offset` even when `data` is a tuple; it should only apply when `data` is `None`.

## Tests
- Python tests live in `tests/`, one file per domain (`test_<domain>.py`). Expected values are
  NumPy-checked (numpy is a test-only dependency and may be used as an oracle). Every file must
  also pass under a standalone run (`sys.modules['numpy'] = None`) except explicit interop tests.
- Keep `tests/test_array.py` green. `numpy_suite.py` and `test_compat.py` are Phase D.

## Gates (every commit)
```sh
E="CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_BUILD_JOBS=4"
cargo fmt --all --check
env $E cargo clippy --workspace --all-targets -- -D warnings
env $E cargo test -p numers --release
uv venv && . .venv/bin/activate && uv pip install maturin pytest "numpy>=2"
maturin develop --release && pytest tests -q
rg -n "unsafe" crates/numers-py/src   # only ffi.rs (+ forbid/deny attributes)
rg -n "import numpy|from numpy" python/numers   # empty
```

Report: commits, line counts of `crates/numers-py/src`, core additions (with why), NumPy
behaviours left out (also in COMPATIBILITY.md), gate output.
