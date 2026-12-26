# NumPy compatibility

`numers` reimplements NumPy 2.x in pure Rust (`crates/numers`). NumPy is not a dependency of the
crate, and interop happens only at the Python boundary through the buffer protocol,
`__array_interface__` and DLPack. This file covers what is implemented, where numers deliberately
differs from NumPy, and what is still missing.

## Coverage

| NumPy | numers module |
| --- | --- |
| `ndarray`, dtypes, casting, promotion (NEP 50) | `array`, `dtype`, `scalar`, `layout`, `storage` |
| ufuncs, `out=`, `where=`, `casting=`, `errstate` | `ufunc`, `err_state` |
| reductions, cumulative and `nan*` functions | `reduce` |
| shape manipulation, indexing, sorting | `shape`, `index`, `sort` |
| array creation, `manip`, math functions, histograms, set routines | `create`, `manip`, `math_fn` |
| complex helpers, `numpy.fft`, `numpy.linalg`, `numpy.random` (`Generator`, `RandomState`) | `complex`, `fft`, `linalg`, `random` |
| `array_repr`, `array_str`, `array2string`, print options | `print` |
| `str_`, `bytes_`, `datetime64`, `timedelta64`, `void` and structured dtypes | `strings`, `datetime`, `structured` |
| `numpy.strings`, `numpy.char` | `string_ops` |
| `datetime64` and `timedelta64` arithmetic, `isnat`, `datetime_as_string`, `busday_count`, `busday_offset`, `is_busday`, `busdaycalendar` | `datetime`, `busday` |
| fields of structured arrays, `numpy.rec`, `numpy.lib.recfunctions` | `structured` |
| `numpy.ma` | `ma` |
| `.npy`: `save` / `load`, records included | `io` |
| `.npz`: `savez`, `savez_compressed`, `load` | `io_npz` |
| `loadtxt`, `savetxt`, `genfromtxt`, `fromregex`, `fromstring` | `io_text` |
| `frombuffer`, `fromfile`, `ndarray.tofile` | `io_binary` |
| `poly`, `roots`, `polyval`, `polyfit`, `polyadd`/`sub`/`mul`/`div`/`der`/`int` | `poly` |
| `numpy.polynomial`: the classes `Polynomial`, `Chebyshev`, `Legendre`, `Laguerre`, `Hermite` and `HermiteE`, the functions of their modules, and `polyutils` | `poly` (`Basis`) |
| `numpy.testing`: `assert_array_equal`, `assert_allclose`, `assert_almost_equal`, `assert_approx_equal`, `assert_array_less`, `assert_array_max_ulp`, `assert_array_almost_equal_nulp`; `numpy.ma.testutils` | `testing` |
| `finfo`, `iinfo` | `limits` (`DType::finfo`, `DType::iinfo`) |
| `base_repr`, `binary_repr`, `format_float_positional`, `format_float_scientific`, `fix`, `isfortran`, `isdtype`, `issubdtype` | `misc` |

How these are checked:
- `.npz` reading is tested on archives that NumPy wrote.
- printf formatting, `savetxt` output, polynomial results, assertion messages and float formatting are compared against goldens that NumPy generated (`crates/numers/tests/data/gen_golden_cases.py`). The tests do not need NumPy to run.

## Array API standard

`numers` follows version 2025.12 of the [Python array API standard](https://data-apis.org/array-api/latest/):
`Array.__array_namespace__()` gives the `numers` module, which has `__array_api_version__` and
`__array_namespace_info__()`. Libraries that dispatch on it, such as SciPy (`SCIPY_ARRAY_API=1`) and scikit-learn
(`array_api_dispatch=True`), then compute with numers and return its arrays.

Where the standard and NumPy disagree, numers mostly does as NumPy:
- 0-d results are scalars (`numers.float64`), not arrays, and cannot be assigned to. `scipy.stats.pearsonr` of two
  1-d arrays does that and fails.
- `floor_divide` of infinities gives NaN, and of a finite number by an infinity -1 or 0.
- `clip` calls its bounds `a_min` and `a_max` first, and the limits in `finfo` are numers scalars.

It does as the standard where NumPy 2.5 does not: `finfo` and `iinfo` take arrays, `fftfreq` and `rfftfreq` take `dtype=`,
and `expm1` of complex infinities is not NaN throughout.

## Intentional differences

### Architecture
- **A single `int64`.** NumPy's `long` and `long long` distinction is gone.
- **`numers.matrix` is deprecated, as in NumPy.** Ufuncs, linear algebra, joins, reductions and shape functions keep a
  matrix a matrix, but `vectorize` and `frompyfunc` give a plain array. Where NumPy's result for a matrix is an accident
  of its methods, numers does not copy it: `ptp`, `median` and `percentile` of all elements give a scalar, `roll`
  without an axis does roll, and `append`, `concatenate` with `axis=None` give a row.
- **No `legacy='1.13'` print options.**
- **Up to 64 dimensions.** `Layout` keeps up to 8 axes inline and handles up to 64 in total.
- **Rust-native state.** `ErrState` and `PrintOptions` are thread-local Rust state. Python's `with errstate(...)` and `with printoptions(...)` wrap them.

### Python layer
- **`ldexp` has no `reduce`, `accumulate`, `reduceat` or `at`**, and `resolve_dtypes` covers only ufuncs with one result and one loop dtype. `power.reduce` and `arctan2.reduce` combine every element from left to right; NumPy 2.5 skips elements of contiguous float data.
- **`signature=` selects only loops with one dtype throughout**; a mix of dtypes raises `NotImplementedError`.
- **Error handling has no `'log'` mode**, and `seterrcall` takes only callables (called as `func(kind, flag)`). `errstate` is thread-local, not a context variable.
- **`Array` methods not ported:** `getfield`/`setfield`, `dump`/`dumps`, `itemset`, `ptp` (removed from `ndarray` in NumPy 2). `setflags` changes only `write`.
- **Float `dot`, `vdot`, `inner` and `linalg.norm` of 1-d arrays sum in numers' own order** (32 lanes in pieces of
  65536 elements, as BLAS kernels do), so they can differ from NumPy's BLAS in the last bits, as BLAS libraries differ
  from each other. Integer dots and `linalg.vector_norm` give NumPy's result exactly.
- **Floating-point errors of ufuncs are worked out from the operands and the result**, not read from the processor.
  For `add`, `subtract`, `multiply` and `divide` they agree with the processor, underflow included. Elsewhere (`power`,
  `square` and the functions) a tiny result that happens to be exact can still report an underflow that the processor
  would not.
- **`nanvar` and `nanstd` take no `mean=`.** A quantile between two equal infinities is that infinity, not NaN.
- **`Array.resize` never invalidates another array's memory.** With `refcheck=False`, views and buffers of the array keep the old memory, where NumPy leaves them pointing at freed memory. Weak references are not checked (arrays do not support them). As in NumPy, `refcheck` can refuse a lone array from Python 3.14 on, and cannot always tell a second name for it.
- **`memmap`** needs an `offset` aligned for the dtype. Only slices and views stay `memmap` instances: copies are plain arrays.
- **`nditer`** refuses writes to a chunk that repeats one element (the stride-0 chunk of a reduction with `external_loop`), as numers does for every self-overlapping view.
- **`Array.flat`** works for more than 32 dimensions.
- **`shares_memory` is always exact:** `max_work` never makes it give up with `TooHardError`.
- **`typecodes`, `sctypeDict` and `ScalarType` list only the dtypes numers has.** `setbufsize` is accepted and changes nothing but `getbufsize()`.
- **`longdouble` is `float64` and `clongdouble` (`complex256`) is `complex128`**: numers has no extended precision. Data of 16-byte floats (`'<f16'`) is refused, not misread.
- **`float128` is IEEE 754 binary128** on every machine: 113 bits in software, not NumPy's `longdouble` (80 bits on x86).
  Ufuncs, reductions, products, norms, sorting, `nan*` functions, quantiles, histograms, `cov`, `polyval` and `testing`
  compute in it, with errors of at most 2 units in the last place for the elementary functions. `linalg` decompositions, `fft`,
  `interp` and `bincount(weights=)` raise `TypeError`, as NumPy's have loops for `float32` and `float64` only or refuse the
  cast. Not there yet: `numers.polynomial`, `polyfit` and `roots` in `float128`, `format_float_*` with fewer digits than the
  shortest, and Python integers past 64 bits as operands (they do go into arrays and `float128(...)`). There is no complex
  dtype of it: with complex numbers it gives `complex128`.
- **`numers.dtypes` classes** take part in `isinstance` and `issubclass`, but `type(dtype)` is always `numers.dtype`. The C types are other names of the sized ones: `LongLongDType` is `Int64DType`.
- **`lib.stride_tricks.as_strided` never leaves the memory of its array**: shapes and strides that would raise `ValueError`, whatever `check_bounds` is.
- **`__array_ufunc__`** of other classes gets the call of a numers ufunc only if they inherit `numers.lib.mixins.NDArrayOperatorsMixin`, and not from methods such as `reduce`.
- **Non-native byte order** (`>f8`) is kept by buffers, files, views, copies and rearrangements (`roll`, `tile`,
  `pad`, `delete`, `permutation`, ...), but elements are converted to native order to compute, so `round`, `unique`,
  `numers.char` and similar give native results where NumPy keeps the order, a reduction refuses a non-native
  `dtype=`, pickles keep the order (NumPy unpickles native), and there are no unaligned arrays. `einsum` always returns a copy
  (in native order), also where NumPy returns a view.
- **`trim_zeros` of nested lists returns an array**; a 1-d list or tuple gives a list or tuple.
- **`numpy.testing` messages lack NumPy 2.4's `Mismatch at index` block**, and `err_msg` is appended last. `result_type` rejects a Python int that does not fit the other operand's dtype (NumPy keeps the dtype). `frompyfunc` returns a plain function over broadcast arrays (no object dtype).
- **`linalg`:** `svd(hermitian=True)` is the plain SVD.
- **I/O:** `load` without `mmap_mode=` reads whole files and `NpzFile` loads every entry at once; text encodings are UTF-8 and Latin-1.
- **NumPy interop:** NumPy functions and ufuncs called on numers arrays run in numers, under NumPy's `errstate`, and return numers arrays. What numers lacks runs in NumPy on converted arguments. A NumPy ufunc called with `out=...` on 0-d numers arrays returns a scalar, because NumPy does not pass `out=...` on. `__array_namespace__` returns `numers`. DLPack export is versioned (1.0, with the read-only flag) when the consumer asks for it, else legacy.
- **NumPy takes numers types as dtypes.** `numpy.dtype(numers.float64)` and `numpy.zeros(3, dtype=numers.dtype('f4'))` work through `__numpy_dtype__`, which looks NumPy up in `sys.modules` and never imports it. `metadata` is not passed on.
- **Subarray dtypes** (`dtype(('i4', (2, 3)))`) exist as dtype objects and fields, and `zeros`, `ones`, `empty` and
  `full` take their axes; `array`, `asarray`, `astype` and the other functions raise `NotImplementedError` for them.
- **Arrays are always aligned:** a view or buffer whose elements would not be aligned for its dtype raises
  `ValueError`; copy the bytes first. Memory of another library that is not aligned (a field of a packed NumPy record)
  comes in as a read-only copy: NumPy would give a writable view.
- **Scalars** have no `getfield`, `setfield`, `dump`, `dumps`, `__array_struct__`, `__array_wrap__` or `__setstate__`. Their `__array_interface__["data"]` is a `memoryview`, not a `(pointer, readonly)` tuple. `round` of booleans keeps bool; NumPy gives float16.
- **`dtype(..., metadata=)` lives on the Python dtype object only.** It survives `dtype(d)`, pickling, copying, `promote_types(d, d)`, `result_type(d)` and `iinfo(d).dtype`. Arrays do not keep it: `zeros(3, dtype=d).dtype.metadata` is `None` (NumPy keeps it on the array, its views, copies and some results), and so `asarray(a, dtype=d)` is `a` itself when only the metadata differs. `copy=` is accepted and has no effect.
- **Known gaps:** Python-int scalar arithmetic does not warn on overflow beyond what the core reports. `arange` takes no complex endpoints.
- **`set_printoptions` has no `override_repr=` or `legacy=`.**

### I/O
- **`frombuffer` copies a borrowed slice.** `frombuffer_owned` takes over an owned buffer without copying when its elements are aligned, and returns a read-only array in that case. The Python layer is responsible for zero-copy views of Python buffers.
- **`fromstring` supports text mode only.** An element that cannot be parsed is an error. NumPy instead stops at that element with a `DeprecationWarning`. The binary mode (`sep=""`) is `frombuffer`.
- **`savez` refuses duplicate names.** It writes ZIP64 records only where sizes need them, whereas NumPy forces them on every entry. NumPy reads both forms.
- **`genfromtxt` converters must return the array's dtype.** Missing, empty and unparseable fields become `filling_values`. The defaults are NaN for floats, `-1` for integers and `False` for booleans.
- **The printf formatter used by `savetxt` and `tofile` is a subset.** It supports conversions `d i u f F e E g G x X o s` with flags `-+ 0#`, width and precision. It does not support `%r`, `%c` or mapping keys.

### Polynomials
- **Legacy `poly*` results are always `float64`, or `complex128` when an input is complex.** NumPy keeps integer dtypes for `polyadd`, `polysub`, `polymul`, `polyder` and `polyval`. `poly1d` arithmetic follows from this: `poly1d([1, 2]) * poly1d([1, 2])` has float coefficients.
- **Polynomial coefficients of object dtype are not supported.** A complex `scl`, `k` or `lbnd` with real coefficients gives a complex series; NumPy raises for a complex `scl`.

### Testing
- **Assertion failures are values.** They come back as `AssertionDiff`, not as a panic. Its `Display` is NumPy's message, and its fields (`Reason::Mismatch` with counts, first index and max abs/rel difference) are available to callers.

### float16
- **Arithmetic goes through float32 as in NumPy's loops**: inputs widen exactly, a weak Python scalar rounds to float16 first, and results round back with NumPy's overflow and underflow flags. `sum`, `prod`, `mean`, `dot`, `matmul`, `einsum` and `correlate` accumulate in float32 and round once; `cumsum`, `cumprod`, `accumulate`, `round`, `var` and `std` round each step like NumPy.
- **A sum along a non-contiguous axis rounds once.** NumPy adds row by row there and rounds to float16 after each row, so `np.full((200, 100), 0.1, np.float16).sum(axis=0)` is `19.9` in NumPy and `20.0` here. This is the float32 pairwise-summation difference made visible by float16's precision.
- **Casts do not report overflow.** `astype(float16)` of `1e5` gives `inf` without NumPy's `overflow encountered in cast`, as for other casts. `nextafter` and `spacing` do not report their overflow either.
- **Not implemented for float16** (`Error::NotImplemented`): `nextafter`/`spacing` with `where`. `numpy.linalg` rejects float16 as NumPy does, except in norms.

### Misc
- **`isscalar` is not in Rust.** A Rust `Array` is never a scalar, so `isscalar` is a type check in the Python layer.
- **`fix` follows the `trunc` ufunc**, so it has the same dtype rules.

### numpy.random
- **The same seed gives NumPy's numbers**, for `Generator` on `PCG64`, `PCG64DXSM`, `MT19937`, `Philox` or `SFC64`, and for the legacy `RandomState` and the module-level functions (`seed`, `rand`, `randn`, `randint`, `normal`, ...), which share one global `RandomState` that threads can use at once. The exceptions are the `multivariate_normal` methods below.
- **`multivariate_normal` with `method='svd'` or `'eigh'` can draw differently from NumPy for the same seed.** `'svd'` is the default of `Generator` and the only method of `RandomState`. The factor's singular/eigen-vector signs come from faer, not LAPACK; NumPy's own depend on the LAPACK it was built with. The distribution is the same, and so is the number of draws taken. `method='cholesky'` matches NumPy exactly for 2-d covariances; from 3-d on, NumPy's BLAS `x @ L.T` can round the last bit differently. The `svd` positive-semidefinite check of `Generator` is not NumPy's `allclose` test (that of `RandomState` is).
- **Not ported:** `BitGenerator.lock`/`capsule`/`ctypes`/`cffi`, reading pickles made by NumPy, and `SeedSequence` objects other than numers' own (`ISeedSequence`).
- **Object and string arrays** cannot be drawn from or shuffled, as elsewhere in numers; lists of any objects can be shuffled.
- **Parameter errors** have NumPy's types, and for `RandomState` its text. A range that overflows in `uniform` is an `OverflowError` with the core's generic message.

## Not yet implemented

Since 1.1.0 strings (`U`, `S`), `datetime64`, `timedelta64` and structured dtypes are computed with, not only stored:
`numers.strings` and `numers.char`, date and time arithmetic, casts, comparisons, sorting and the business-day
functions, fields of records, `sort(order=)`, `numers.rec`, `numers.lib.recfunctions`, records in `.npy` and text
files, and `numers.ma`. What is still missing raises `NotImplementedError` (or `AttributeError` for a missing name):
- for times: `diff`, `clip`, `histogram`, the `nan*` functions and `median`, `percentile` and `quantile`; time zones in
  date strings; `savetxt` of times. `"today"` is the date in UTC, where NumPy takes the local one;
- `numers.char.split`, `rsplit` and `splitlines` (they need object arrays), and `encode`/`decode` with encodings other
  than UTF-8, ASCII and Latin-1;
- subclasses of `numers.Array` other than `ma.MaskedArray` and `matrix`: indexing and ufuncs give plain arrays (there is no
  `__array_wrap__`), so a masked array of such a subclass has plain data after them.

`numpy.dtypes.StringDType` (`dtype('T')`) has casts, comparisons, `+`, `*`, sorting, `numers.strings`, `na_object` and
`coerce`. It does not go into `.npy` files, structured fields, memory maps or `__array_interface__`, and `savetxt`,
`genfromtxt`, `eye`, `pad`, `triu`, `tril`, `trim_zeros`, `ufunc.at`, `round`, `clip`, `imag` and `nan_to_num` do not
take it. `isin` and the set operations find a NaN-like missing value equal to another, which NumPy does not.

The object dtype is not planned. `numpy.object_`, `f2py`, `core`,
`get_include` (numers has no C API) and `test` are left out by design; the `AttributeError` for them says why.

Differences in what works:
- A dtype without a buffer format (times and raw bytes) goes to NumPy through `__array_interface__`.
- `dtype.flags` has the bits 8, 16 and 128; NumPy 2.5 adds internal ones that depend on how the dtype was written.
- `dtype((numpy.record, ...))` is a plain structured dtype.
- The layouts of structured dtypes are kept for the life of the process.

Callable-based APIs (`vectorize`, `frompyfunc`, `apply_along_axis`, `apply_over_axes`, `fromfunction`, `fromiter`) live in the Python layer. They use the Rust building blocks `misc::apply_along_axis` and `misc::from_iter`.
