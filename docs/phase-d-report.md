# Phase D: NumPy's test suite against numers v2

## 1.0.0-rc.1, 2026-12-18

NumPy 2.5.5 passes 27,309 of its own tests in these 20 modules. numers passes **20,698 (75.8%)**. 6,396 fail, of
which 1,681 by design (`tests/numpy_suite_known.txt`), and 215 do not run. Without the by-design ones it is 80.8%.
Measured at 5ae3272; `test_multiarray` again at f698e92, after the `sort(kind='quick')` fix, which only that module needed.

| module | NumPy passes | numers passes | broken | not run |
|---|---|---|---|---|
| _core/test_array_coercion (lenient) | 225 | 18 | 207 | 0 |
| _core/test_einsum | 78 | 44 | 34 | 0 |
| _core/test_errstate | 8 | 5 | 3 | 0 |
| _core/test_function_base | 40 | 17 | 23 | 0 |
| _core/test_half | 39 | 9 | 30 | 0 |
| _core/test_indexing | 106 | 40 | 66 | 0 |
| _core/test_item_selection | 294 | 87 | 207 | 0 |
| _core/test_multiarray (lenient) | 14260 | 13104 | 1156 | 0 |
| _core/test_nep50_promotions (lenient) | 442 | 21 | 421 | 0 |
| _core/test_numeric (lenient) | 1706 | 231 | 1476 | 0 |
| _core/test_scalarmath (lenient) | 1581 | 1271 | 310 | 0 |
| _core/test_shape_base | 213 | 96 | 117 | 0 |
| _core/test_ufunc (lenient) | 867 | 133 | 522 | 212 |
| _core/test_umath (lenient) | 4727 | 4279 | 448 | 0 |
| fft/test_pocketfft | 151 | 73 | 78 | 0 |
| lib/test_function_base (lenient) | 1425 | 523 | 903 | 0 |
| lib/test_index_tricks | 66 | 50 | 16 | 0 |
| lib/test_shape_base | 77 | 58 | 19 | 0 |
| lib/test_twodim_base | 37 | 28 | 9 | 0 |
| linalg/test_linalg (lenient) | 503 | 204 | 299 | 0 |
| random/test_generator_mt19937 | 322 | 283 | 39 | 0 |
| random/test_random | 142 | 127 | 13 | 3 |

Largest causes left: dtypes numers lacks (strings, dates, `object`, structured, `longdouble`), `dtype.newbyteorder` (440),
harness noise in `test_nep50_promotions` (384), `ufunc.at` on a non-array (213), and the names and parameters planned
for rc.2.

The rest of this file is the first run, before `random`, `fft`, `linalg` and I/O landed.

Run on 2026-12-17, branch `v2/phase-d-suite` (= `v2/phase-c` at b506111), NumPy 2.5.5, one full run of
`python tests/numpy_suite.py --json out.json` (all 20 modules ran; about 10 minutes on 8 cores).
This is a measurement only. No numers code was changed. linalg, fft, random and I/O are still being built by
other agents, so their rows (and the causes that come from them) will change first.

## How the harness works (`tests/numpy_suite.py`)
- Each NumPy test module is copied and run twice: once as shipped (the baseline) and once with `numpy`
  swapped for numers. Only tests that pass with NumPy and fail with numers count as **broken**.
- The swap is an import shim (`_numers_shim`, written into the temp dir). `import numpy as np`,
  `from numpy import ...` and `from numpy.<public sub> import ...` resolve to numers. A name numers lacks
  becomes a placeholder that fails only the test that touches it (`numers lacks numpy.x`).
- While pytest collects, a missing name is borrowed from numpy and logged, so that parametrize lists and
  class bodies can be built. This run borrowed `typecodes`, `float16/half`, `longdouble`, `clongdouble`,
  `einsum`, `dot`, `kron`, `ndarray`, `ma`, `fft`, `lib.stride_tricks`, `random.RandomState/Generator/...`,
  `linalg.norm/matrix_power/matrix_rank/multi_dot`, `_core` and a few more.
- `numpy.testing` names come from `numers.testing`. Names it lacks fall back to `numpy.testing`, because they
  are the tests' own assertions: `IS_WASM`, `HAS_REFCOUNT`, `IS_64BIT`, `IS_PYPY`, `suppress_warnings`,
  `assert_warns`, `assert_no_warnings`, `assert_array_almost_equal_nulp`, `assert_string_equal`,
  `assert_no_gc_cycles`, `break_cycles`, `temppath`, `tempdir`, `runstring`, `measure`, ... Private
  `numpy._core` / C test-helper imports stay on numpy.
- The shim imports `numers.random/linalg/fft/...` eagerly. Without that, `numers.random` is not an attribute
  of `numers` until it is imported explicitly (NumPy imports it lazily). That is gap A1 below.
- **lenient** rows are modules whose class bodies or module code call numers with by-design-unsupported input
  (object or structured dtype, `'>u4'`, `'V6'`). They cannot be collected even with borrowing, so they are rerun
  with every `np.x` evaluated during collection taken from numpy. Their parametrize values are numpy objects
  handed to numers. That adds harness noise (cause E1) and can occasionally produce a pass that tests numpy.
- `--tb=native` is needed: pytest's default traceback rendering takes about 0.7 s per failure, which made
  `test_multiarray` (13k failures) take more than 30 minutes.
- `matrixlib/` tests (legacy `np.matrix`) are excluded.

## Results per module

| module | NumPy passes | numers passes | broken | not run |
|---|---|---|---|---|
| _core/test_array_coercion (lenient) | 225 | 18 | 207 | 0 |
| _core/test_einsum | 78 | 0 | 78 | 0 |
| _core/test_errstate | 8 | 5 | 3 | 0 |
| _core/test_function_base | 40 | 17 | 23 | 0 |
| _core/test_half | 39 | 5 | 34 | 0 |
| _core/test_indexing | 106 | 40 | 66 | 0 |
| _core/test_item_selection | 294 | 10 | 284 | 0 |
| _core/test_multiarray (lenient) | 14258 | 635 | 13623 | 0 |
| _core/test_nep50_promotions (lenient) | 442 | 11 | 431 | 0 |
| _core/test_numeric (lenient) | 1706 | 209 | 1498 | 0 |
| _core/test_scalarmath (lenient) | 1581 | 1258 | 323 | 0 |
| _core/test_shape_base | 213 | 94 | 119 | 0 |
| _core/test_ufunc (lenient) | 867 | 125 | 530 | 212 |
| _core/test_umath (lenient) | 4727 | 3800 | 927 | 0 |
| fft/test_pocketfft | 151 | 32 | 119 | 0 |
| lib/test_function_base (lenient) | 1425 | 472 | 954 | 0 |
| lib/test_index_tricks | 66 | 46 | 20 | 0 |
| lib/test_shape_base | 77 | 47 | 30 | 0 |
| lib/test_twodim_base | 37 | 28 | 9 | 0 |
| linalg/test_linalg (lenient) | 503 | 0 | 0 | 503 |
| random/test_generator_mt19937 | 322 | 229 | 93 | 0 |
| random/test_random (lenient) | 142 | 3 | 139 | 0 |

Total: NumPy passes 27,307. **19,510 of them fail with numers**, and 715 do not run: 503 are linalg, whose
collection fails even in lenient mode (E2), and 212 are `test_ufunc` parametrize ids that changed.
About 1,690 of the 19,510 are by design (category d, listed in `tests/numpy_suite_known.txt`).

These counts are much worse than the real gap. **About 10,100 failures come from the legacy `np.random` API**
(`RandomState`, `seed`, `randint`, `rand`, `normal`, ...). The tests use it to build input data, so those
tests never reach the function they test. Re-run once `numers.random` lands before reading `test_multiarray`.

## Causes, ranked by tests explained (excluding category d)
Categories: (a) missing in the numers-py binding, (b) missing in core, (c) behaves differently from NumPy,
(e) harness. One line per root cause: count, then example test ids.

| # | cause | cat | tests | examples |
|---|---|---|---|---|
| 1 | Legacy `numers.random` API not implemented: `RandomState` 7766, `seed` 1546, `randint` 312, `normal` 162, `permutation` 57, `random` 29, `rand` 21, `default_rng` attr 34 (+150 `lacks random.default_rng` when imported by name, +63 `lacks random.RandomState`) | b (in progress) | ~10,140 | `test_multiarray.TestDot::test_dotmatmat`, `test_item_selection.TestPut::test_simple[raise-l]` |
| 2 | `numers.iinfo` missing (`finfo` +62); core has neither | b | 3,591 | `test_multiarray.TestCreation::test_too_big_error`, `test_half::*` |
| 3 | `numers.dtype(..., metadata=)` keyword not accepted (core `dtype.rs` mentions metadata) | a | 1,262 | `test_numeric` (1261), `test_array_coercion.TestAsArray::test_dtype_identity` |
| 4 | numers scalar types and dtypes are not accepted by numpy (`np.dtype(numers.float64)` raises "Could not convert ... to a NumPy dtype"), so numers types cannot be handed back to NumPy | c | ~190 (+503 linalg not collected) | `test_umath::test_memoverlap_accumulate_cmp[bitwise_or-?]`, `test_numeric.TestClip::test_simple_int64_inout` |
| 5 | Lenient-mode artefact: numpy scalar types from parametrize compared with numers results (`numpy.bool is numers.bool`) | e | ~400 | `test_nep50_promotions::test_integer_comparison[eq-9-uint64]` |
| 6 | float16/half not in this branch yet (`unsupported dtype: float16`, `lacks float16`) | b (C6 in progress) | ~160 | `test_einsum.TestEinsum::test_einsum_sums_float16`, `test_half::*` |
| 7 | `numers.fft` module missing | b (in progress) | 178 | `test_pocketfft::*` |
| 8 | Generic core error `ValueError: invalid value` hides the real cause (put/take/einsum paths) | c | 145 | `test_item_selection` (57), `test_multiarray` (52) |
| 9 | ufunc API gaps: `ufunc.at` with a non-array first operand (88), `out=` arrays of another type rejected (44), `frexp`/`ldexp` `out=` (24), `matvec`/`vecmat` missing (10), no FloatingPointError under errstate (12) | a/c | ~180 | `test_ufunc.TestUfunc::test_ufunc_at_inner_loops_complex[add-F]`, `test_multiarray.TestMatmul::test_empty_out` |
| 10 | `einsum`, `einsum_path` and top-level `dot` not exported, though core has `einsum`/`dot` in `linalg.rs` | a | 98 | `test_einsum.TestEinsum::test_einsum_sums_uint8`, `test_einsum::test_overlap` |
| 11 | sort/argsort parameters: `sort(stable=)` 45, `argsort(descending=)` 44 | a/b | 89 | `test_multiarray.TestMethods::test_sort` |
| 12 | quantile/percentile: methods other than linear/lower/higher/midpoint/nearest (40), `weights=` (20), `dtype=`/`out=` (18), `spacing` casting (20) | b | ~100 | `test_function_base.TestPercentile::test_api` |
| 13 | I/O functions missing: `fromstring` 28, `fromfile` 17, `loadtxt` 12, `frombuffer` 10 | b (in progress) | 67 | `test_multiarray.TestIO::test_bool_fromstring` |
| 14 | `IndexError: index N is out of bounds` where NumPy succeeds (fancy and flat assignment) | c | 70 | `test_multiarray` (69), `test_array_coercion.TestBadSequences::test_growing_list` |
| 15 | `concatenate(..., out=, dtype=)` treats an array as the dtype ("data type array([..]) not understood") | c | 65 | `test_shape_base.TestConcatenate::test_out_and_dtype[no-f4-None]` |
| 16 | `numers.typecodes` missing (also blocked collection of 5 modules before borrowing) | a | 45 | `test_multiarray.TestMethods::test_searchsorted_type_specific` |
| 17 | `Array.flat` (28) and `Array.resize` (11) missing; core has `resize` in `manip.rs` | a | 39 | `test_indexing.TestFlatiterIndexing::test_flatiter_indexing_slice` |
| 18 | `bincount` (35, core has it in `index.rs`) and `broadcast` object (20) not exported | a | 55 | `test_function_base.TestBincount::test_with_minlength_and_weights` |
| 19 | non-native byte order: `'>f4'`/`'>u4'` dtypes and `dtype.newbyteorder` | b | ~30 (+ blocked `test_nep50` collection) | `test_shape_base` (10), `test_indexing.TestMultiIndexingAutomated::test_multidim` |
| 20 | `copy=np._CopyMode.X` not accepted (only bool) | a | 24 | `test_multiarray.TestArrayCreationCopyArgument::test_order_mismatch[C-C-arr0]` |
| 21 | `vectorize(signature=)` | b | 11 | `test_function_base.TestVectorize::test_signature_simple` |

Harness issues still open:
- E1, lenient noise: numpy dtype objects or classes passed to numers (`data type <class 'numpy.longdouble'> not
  understood`, `cannot make an array of <class 'numpy.dtypes.BoolDType'>`). Partly counted under 4 and 5.
- E2: `test_linalg` is not collected at all, because its module level does `np.dtype(numers.float64)`
  (cause 4). Fixing 4 fixes E2.
- The rest of the 545 message groups are each under 20 tests. Regenerate them with `--json`, then group by message.

## Category (d), by design (`tests/numpy_suite_known.txt`, regenerated)
object dtype 718 · longdouble/clongdouble 434 · str/bytes/void/structured 272 · ndarray/subclass/ma/matrix
identity 177 · datetime/timedelta 76 · private numpy internals 10. The file is generated by message pattern,
so a test that is by design but first fails on a missing name (for example `random`) is not listed yet.

## Next steps
Re-run after random, fft, linalg and I/O land. Then fix 2, 3 and 4: three small items worth about 5,000 tests.
