# Changelog

All notable changes to this project are listed here.
The format is [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [2.4.0] - 2026-12-29

numers follows NumPy 2.6, with what it added, changed and deprecated.

### Added

- `top_k`, `minmax`, `ma.minmax`, `ma.unwrap` and `ma.assert_array_equal`; `descending=True` in `partition` and
  `argpartition`.
- The abstract dtype classes `dtypes.NumberAbstractDType`, `IntegerAbstractDType`, ..., which `isdtype` takes too, and
  `typing.Array0D` to `Array4D`.
- Scalars have `__dlpack__`, read-only unless a copy is asked for. Timedeltas can be divided by `bool`, and `positive` takes
  `bool`.
- `datetime` objects with a time zone, as the time in UTC and with NumPy's `UserWarning`; complex types of `ctypes` as dtypes;
  `bytes` as the names of flags of arrays and `nditer`; `include_initial` in `cumulative_sum` of strings; `einsum` of one
  operand of any dtype, if nothing has to be added up.
- `StringDType` arrays convert to `U` and `S` without a size, as wide as their longest string.

### Changed

- `random.Generator.poisson` and `negative_binomial` are more accurate for large means, and so may give other samples for the
  same seed than before. `RandomState` keeps its samples.
- `unwrap` keeps the dtype of its input, integers and `float16` too, and takes periods of any sign; unsigned integers and
  complex numbers are a `TypeError`.
- `nansum`, `nanmean`, `nancumsum`, `nanargmin` and `nanargmax` skip `NaT`.
- `intersect1d` of signed integers with `uint64` gives `int64`, not `float64`.
- `insert` gives an `IndexError` for every index out of bounds, and reads a list of booleans as a mask.
- Python integers that do not fit the dtype are an `OverflowError` in `ufunc.at`, `ufunc.outer`, `concatenate` and `choose`.
- A missing value of `StringDType` that is like NaN is unequal (`!=`) to everything. Bytes that are no UTF-8 are a
  `UnicodeDecodeError`.
- `m8[ns]` and `m8[1000ps]` are equal dtypes, and need no cast.
- `unique` keeps the byte order of its input, and `equal_nan=False` holds for `StringDType` too.
- `ones` of a `datetime64` without a unit, and `resolve_dtypes` with a Python type for an output, are errors. So are Python
  numbers in a ufunc with `casting="no"` or `"equiv"` that do not have its dtype already.
- `numers.load` of a broken `.npz` raises `zipfile.BadZipFile`, not `OSError`.
- `linalg.qr` no longer takes the modes `"full"` and `"economic"`.
- Deprecated, with NumPy's warnings: integers of any kind added to times or subtracted from them; `isfortran`; `dot` of
  arrays that puts the axes of the second one in the middle; FFTs over no axes; `append` where a Python number would change the dtype; `isdtype` with a dtype instance; `require` with several
  requirements in one string; `einsum` with a `dtype` that it ignores.

### Fixed

- `i0` of large numbers and of infinity, `reciprocal(0j)`, `spacing(nan)`, and `linspace` between equal infinities.
- `gradient` over large integer coordinates, such as times in nanoseconds, which lost their last digits.
- `fromroots(roots, domain=None)` of one root, or of equal ones, gave NaN.
- Norms of a negative order warn no more about vectors with a zero, and `concatenate` finds one dtype for all arrays at once:
  `int8`, `uint8` and `float16` give `float16`.
- `mean` and `nanmean` of timedeltas into an `out` of a finer unit keep the fraction.
- Threads can call `SeedSequence.spawn` at once. More than 2**32 - 1 children are an `OverflowError`.
- `put` into masked arrays with a hard mask repeats short values and follows `mode`.

## [2.3.1] - 2026-12-28

numers 2.3.1 corrects norms of arrays with NaN, and makes complex numbers with real ones, norms and calls on single numbers
faster.

### Changed

- Arithmetic and comparisons of complex arrays with real ones, or of `complex64` with `complex128`, are about ten times as
  fast: the operand that has to be converted was converted one number at a time. `astype("complex64")` of a `complex128`
  array is three to seven times as fast.
- `linalg.norm`, `vector_norm` and `matrix_norm` of orders other than 2 are three to ten times as fast on large arrays.
- A numers scalar next to an array, as in `a[0] * u`, and a ufunc of one number take the short path of small arrays: about
  twice as fast.
- `float`, `int`, `complex`, `bool`, `str` and `bytes` as a dtype are read about five times as fast, and `finfo` of a type or
  dtype that was asked for before is a lookup.

### Fixed

- `linalg.norm`, `vector_norm` and `matrix_norm` of orders `inf` and `-inf`, and of matrices also 1 and -1, passed over NaN
  and gave a number; they give NaN, as NumPy does.

## [2.3.0] - 2026-12-28

numers 2.3.0 is about speed: Fourier transforms, elementary functions of `float32`, `sin` and `cos`, and complex numbers.

### Added

- In Rust, `Complex<f32>` and `Complex<f64>` implement `bytemuck::Pod`, so that slices of them can be seen as those of
  another library's complex numbers, such as faer's, without a copy.

### Changed

- `numers.fft` is two to five times as fast from about 1,000 elements, less so for a million, and more exact: butterflies
  of radix 8 and 4 that use vectors, and transforms of half the length where the input is real. The last digits differ
  from before.
- `sin` and `cos`, and `tan` of `float32`, use vectors now, as they were meant to: five times as fast or more.
- With AVX-512, `float32` has vector kernels for `sinh`, `cosh`, `expm1`, `log1p`, `log2`, `log10`, `exp2`, `cbrt`,
  `power`, `arctan2` and the inverse functions, and strided operands of these functions use them too, for `float64` as
  well. `angle` of complex numbers is several times as fast. `arctan2` uses vectors without AVX-512 too.
- Complex numbers: `*` and `abs`, `@`, `dot`, `vdot`, `vecdot` and `linalg.norm` are 3 to 20 times as fast. `norm` sums
  squares as NumPy does, so it overflows where NumPy's does.
- `numers_pyo3::guard` and `err_state` read the error state by a C function instead of `numers.geterr()`. Modules built
  with the numers-pyo3 of 2.2.0 work as before.

## [2.2.0] - 2026-12-27

numers 2.2.0 makes small things cheaper: operators on single numbers, and arrays on their way to and from extension
modules in Rust, such as sciers.

### Changed

- numers-pyo3 passes arrays between Python and an extension module by a table of C functions instead of the buffer
  protocol, in about a fifth of the time: `Arg` and `to_python` cost less than half a microsecond each. Both the
  Python package and the crate have to be of this version; with an older one of either, arrays go the old way. What
  `to_python` returns has no `base` any more, as an array made in Python, unless it is read-only.
- Operators on scalars (`x * y`, `2.0 * x`, `x < y`, `-x` of `float64`, `float32` and integers, such as `a[i]` gives)
  are about ten times faster. Results, dtypes and warnings are the same. In Rust, `Ufunc::on_numbers` and
  `Ufunc::on_number` do the same without an array.

## [2.1.0] - 2026-12-26

numers 2.1.0 is faster and closer to NumPy: every failure of NumPy's own test suite that had no explanation is fixed or
listed with its reason, and `float128` has the elementary functions and the functions of whole arrays. On the README's
benchmark numers runs at 1.44x NumPy's speed on average (geometric mean of 3,438 timings); on one and the same machine
the code measured for 2.0.0 gave 1.12x and the speed work of 2.1.0 1.45x. The
[README](https://github.com/partum55/numers/blob/main/README.md#benchmarks) has the details.

### Changed

- Many functions that were slower than NumPy's are faster, on one thread and on several:
  - matrix products, `inv`, `solve`, `det`, `cholesky`, `qr`, `eigh` and `eigvalsh` from about 200x200 on share their
    work between the threads better; `matmul` of two vectors uses threads;
  - `cumsum` and `cumprod`, operations of arrays of different dtypes (a mask times floats, integers plus floats),
    `sum(axis=1)` and `trace`;
  - every call on small arrays does less besides its work: ufuncs, slices, `ravel`, `reshape`, `take`, `a[idx]`,
    `concatenate`, `tolist`, `tobytes`, reductions of a whole array;
  - copies of transposed arrays and of columns, and so `ascontiguousarray`, `asfortranarray`, `column_stack`,
    `dstack` and `c_`; `add.at`;
  - `sort`, `partition` and `argpartition` of `float64` and `int64` with AVX-512, also on threads, `unique`, `argmax`,
    `argmin`, `lexsort`, `bincount`, `ravel_multi_index`, `unravel_index`;
  - arithmetic, comparisons, sums and unit casts of dates, `datetime_as_string`, `busday_offset`, `numers.strings`,
    `divmod`, `//`, `%` and `fmod` of floats;
  - `numers.random`: every distribution that draws floats, `integers`, `binomial`, and all of the legacy
    `RandomState`. The numbers drawn for a seed are the same.
- `empty`, `empty_like` and Rust's `Array::empty` no longer fill numbers, dates and raw bytes with zeros: as in NumPy,
  an element holds whatever its memory held before, until it is written. Text and records are still zeros.
- With several threads, matrix decompositions of 192x192 and larger may differ from before in the last digits, as
  they already did from one machine to another.
- On processors whose cores run two threads each, a matrix product, a decomposition and `a[indices]` take one thread
  per core instead of two, which slowed each other down. `NUMERS_NUM_THREADS` still sets the number for everything.
- `argpartition` puts the elements on each side of `kth` in another order than before.
- In Rust, two types grew, so code that names all of their parts has to be adapted: `io_text::GenFromTxt` has new
  fields (end a literal with `..GenFromTxt::default()`; it is no longer `UnwindSafe`), and `MixedUfunc` has the variant
  `Isnat`, which makes `MixedUfunc::ALL` longer.
- `numers::layout::INLINE_NDIM` is 4 instead of 8: arrays of up to 4 dimensions keep their shape without an
  allocation, and an `Array` takes 128 bytes instead of 256.

### Added

- The elementary functions, `power`, `fmod`, `divmod`, `frexp`, `clip` and the other ufuncs, `accumulate`, `reduceat` and
  `at` of `float128`, and the functions of whole arrays in it: products, norms, `cumsum`, `linspace`, `arange`, `sort`
  based functions, `nan*`, `median` and the other quantiles, `histogram`, `cov`, `convolve`, `gradient`,
  `polyval`, `pad`, set operations and `numers.testing`. Python integers of any size go into it.
- `genfromtxt` takes `usemask`, `defaultfmt`, `autostrip`, `replace_space`, `deletechars`, `max_rows`, columns of fixed
  widths, and converters with structured dtypes and by name.
- `usemask=True` in `numers.lib.recfunctions`: `merge_arrays`, `append_fields`, `stack_arrays`, `join_by`.
- `signature=` of a ufunc takes several dtypes, and `frompyfunc` gives a ufunc with
  `reduce`, `at` and the other methods.
- Subclasses of `numers.Array` are kept as in NumPy, through `__array_finalize__` and `__array_wrap__`. The methods of
  ufuncs hand a call over to `__array_ufunc__`, and `sum`, `max` and similar call a method that a subclass wrote with
  only the arguments given.
- `datetime_as_string(timezone=)` takes `'local'` and `tzinfo` objects.
- `set_printoptions(override_repr=)`, `load(max_header_size=)`, pickling without copying (protocol 5), `tril` and
  `triu` of strings, dates and records, and `encode`/`decode` of `numers.strings` with every codec of Python.

### Fixed

- `Generator.choice(p=)` draws NumPy's numbers for the same seed; with `replace=False` it drew others.
- Complex `log` near the unit circle, `arcsin`, `arcsinh` and their relatives lost digits; complex `power` gave `inf`
  where NumPy gives `nan`.
- Indexing with an empty array next to other index arrays put its axes in the wrong place.
- `einsum` adds long sums pairwise and rounds `float16` once, and returns a view where NumPy does.
- `fft` of prime lengths is more exact.
- `loadtxt(max_rows=)` leaves the rest of an open file for the next call, and `load` can be called again on a stream
  with several arrays.
- Writing into an unaligned field of a packed record changes the record.
- `isin` of `int64` with `uint64` compares exactly instead of as `float64`.
- `"today"` is the local date, as in NumPy.
- Copies, sorts and joins of text fields without width (`S0`, `U0`) read memory that was not theirs and could crash.
- `np.str_("a") + array` raised `TypeError`; `==` of records leaves an object with a higher `__array_priority__` or
  `__array_ufunc__ = None` to compare itself.
- `union1d` and the other set operations of times raised `ValueError`.
- `datetime_as_string` writes units whose count does not fit 64 bits; `complex64(1j, 1j)` is an error.
- `array(memmap, subok=True)` raised `TypeError`; `structured_to_unstructured` of a `recarray` gives a `recarray`.
- `polyval` of a masked array keeps the mask, and `numers.testing` puts `err_msg` after the header, as in NumPy.
- `isnat` is a ufunc, and `diag` of a matrix is a read-only view, as in NumPy.
- `any`, `max`, `sum` and the other reductions of a subclass go through its `__array_ufunc__`, and functions of several
  arrays give the class with the highest `__array_priority__`.
- Many errors and warnings have NumPy's type, order and text, among them those of `bool` given as a size or an axis,
  of buffers, DLPack and `__array__`.
- `trace` warns about an overflow and rounds as NumPy's does.
- A slice with bounds that do not fit in 64 bits is clipped, as in NumPy, instead of an `OverflowError`.
- `squeeze` of an array without axes of length 1 gives the array itself, as in NumPy.

## [2.0.0] - 2026-12-24

numers 2.0.0 closes a soundness hole in the Rust library, which changes how Rust code writes into arrays; the
Python package keeps its API. It adds `numers-pyo3` for extension modules of your own, `float128`, `memmap`,
`nditer`, `matrix` and much of what was left of NumPy's API, and fixes many differences from NumPy.
On the README's benchmark, numers runs at 1.14x NumPy's speed on average (geometric mean of 3,389 timings, commit
`addc96e`), and 1.1.0 at 1.10x on the same machine; the
[README](https://github.com/partum55/numers/blob/main/README.md#benchmarks) has the details.

### Breaking (Rust library)

- Safe code could change the elements behind a `&[T]` it held, through another handle of the same array. Every write
  now needs the memory to itself:
  - `set_scalar`, `set_element`, `set`, `sort_in_place`, `partition_in_place`, `for_each_strided_mut` and
    `for_each_row_mut` take `&mut self`;
  - functions that write into an array of yours take an `ArrayMut` instead of `&Array`: `out=` arguments (also in
    `ReduceOptions` and `GufuncOptions`), `copyto`, `put`, `place`, `putmask`, `fill_diagonal`, `Ufunc::at`, `assign`,
    `shuffle`, the `*_into` methods and the others;
  - `Array::writer()` gives one, or `Error::Shared` while a view, a clone or an export uses the memory;
    `unsafe { a.writer_shared() }` writes through views as NumPy does;
  - the writes of `MaskedArray` refuse shared data too, and have `unsafe` `*_shared` forms;
  - `NdIter::new` and `nditer::nested` are `unsafe`.
- `dtype::Item` is sealed: an implementation outside the crate could make safe code read out of bounds.

  The Python package behaves as before.

### Added

- The `numers-pyo3` crate, for extension modules of your own: `numers.Array` arguments and results without copying,
  `numers.errstate` around a computation, and `numers::Error` as the exceptions that numers raises.
- For Rust libraries on numers: `numers::threads::install` runs a closure on numers' thread pool; the `faer` feature
  views a 2-d array as a faer matrix with no copy (`Array::as_faer`, `ArrayMut::into_faer_mut`); `+`, `-`, `*`, `/`
  and unary `-` work on `&Array`, and panic on mismatched shapes as `ndarray` does.
- Cargo features `io` (`.npy`, `.npz`, memory maps), `ma` and `random`, all on by default: turning them off makes a
  smaller and faster build.
- `numers.typing` (`NDArray`, `ArrayLike`, `DTypeLike`, `NBitBase`); `ndarray`, `dtype` and the number classes take
  parameters in annotations, and the stubs say so to type checkers.
- `numers.random`: the bit generators `PCG64DXSM`, `Philox` and `SFC64`, bit for bit NumPy's, and the modules
  `random.bit_generator` and `random.mtrand`.
- `numers.emath`, which gives complex results outside the real domain (`numers::scimath` in Rust).
- `longdouble` as a name of `float64`, `clongdouble` and `complex256` as names of `complex128`, also as dtype strings
  (`'g'`, `'G'`).
- `float128`: IEEE 754 binary128, about 34 digits, the same on every machine, in software and in Rust
  (`numers::f128`, `DType::F128`). Arrays and scalars take arithmetic, comparisons, `sqrt` and rounding, reductions,
  sorting, `unique` and casts; other functions raise `NotImplementedError`. NumPy has no such type, so `.npy`, the
  buffer protocol and `__array_interface__` refuse it.
- `numers.lib`: `stride_tricks` (`as_strided`, `sliding_window_view`; `numers::stride_tricks` in Rust), `mixins`,
  `format`, `array_utils`, `introspect`, `npyio`, `scimath`, `NumpyVersion`, `Arrayterator`.
- `numers.dtypes`, `numers.ctypeslib`, `flatiter`, `info`, the rest of `numers.testing` and `numers.exceptions`.
- `getfield`, `setfield`, `dump` and `dumps` on arrays and scalars.
- The `like=` argument of the array creation functions (`__array_function__`, NEP 35).
- `numers.register_as_ndarray()`, off by default: `isinstance(a, numpy.ndarray)` is true for numers arrays.
- `dump` and `dumps` of arrays take `protocol`.
- `a.view(numpy.matrix)` and other NumPy array classes give NumPy's view of the same memory, so that NumPy code
  works on registered arrays.
- The other byte order (`dtype(">f8")`, `newbyteorder`, `DType::Swapped` in Rust): buffers, `.npy` files and memory
  maps keep it, `astype` converts both ways, rearrangements keep it too, and computations give native results.
- Subarray dtypes on their own (`dtype(('i4', (2, 3)))`, `dtype * n`), taken by `zeros`, `ones`, `empty` and `full`;
  `dtype()` of `bytes` and of `ctypes` types; `var(mean=)` and `std(mean=)` (`numers::reduce::moment_about`);
  `conjugate(out)`, `astype(subok=)`, `shares_memory(max_work=None)`.
- `numers.dtypes.StringDType` (`dtype('T')`), strings of any length, with `na_object=` and `coerce=`: casts,
  comparisons, `+`, `*`, sorting, `numers.strings`, pickling (`numers::VString` in Rust). `.npy`, structured fields
  and `savetxt`, `eye`, `pad`, `genfromtxt` do not take it.
- `numers.memmap`, arrays on memory-mapped files (modes `r`, `r+`, `w+` and `c`), `numers.load(..., mmap_mode=)` and
  `numers.lib._format_impl.open_memmap`. Slices and views stay memory-mapped.
- `numers.nditer` and `numers.nested_iters`, with buffering, external loops, reductions and allocated operands.
- `numers.matrix`, `numers.asmatrix`, `numers.bmat`, `numers.matlib` and `r_['r', ...]`, `r_['c', ...]` and matrix
  strings in `r_` and `c_`, deprecated as in NumPy (`PendingDeprecationWarning`). Operators, methods, indexing,
  ufuncs and the functions for which NumPy does (`concatenate`, `dot`, `linalg.inv`, `median`, ...) keep a matrix a
  matrix.

### Changed

- Optimized builds have less code to compile: the loop and row drivers are no longer copied for every
  element type and closure they run.
- The `AttributeError` for `object_`, `f2py`, `core`, `get_include` and `test` says why numers leaves them out.
- Arrays pickle in native byte order, as NumPy's do.
- `numers.ma.MaskedArray` is a subclass of `numers.Array` (as in NumPy), and `ma.masked_array` is the class itself.
  `numers.sum(a)`, `sort`, `zeros_like`, `flip`, `tile` and the like keep or use the mask of `a`.
- `a[0, ...]` is an array without axes that shares memory with `a`, where it was a scalar.
- `numers.asarray` of an array subclass (`matrix`, `recarray`) returns a plain `Array` on the same memory, as
  NumPy does; `numers.asanyarray` keeps the subclass. `array`, `copy`, `ascontiguousarray`, `require` with `'E'`,
  `asarray_chkfinite`, `ravel`, `diagonal`, `trace` and `apply_over_axes` give plain results for a matrix.

### Fixed

- Large matrix products and decompositions called from the tasks of a program's own rayon pool could deadlock.
- Linear algebra no longer sets faer's parallelism, one setting of the whole process: a Rust program that uses faer
  too keeps its own.
- `linalg.solve`, `inv` and `matrix_power` refused badly scaled matrices, such as `diag(1, 1e-17)`, as singular,
  and `cholesky` refused them as not positive definite. Both now fail as LAPACK does: on a pivot of exactly 0, or
  one that is not positive.
- Threads no longer write an output whose elements share memory (`as_strided(writeable=True)`): it is written in
  order, as NumPy writes it.
- Unaligned foreign memory (a field of a packed NumPy record) is imported as a read-only copy, so a write raises
  instead of being lost.
- `__array_interface__` with `data` as a buffer (`bytes`, as Pillow's images give it) or `None`, with `offset`.
- Linear algebra on several Python threads at once no longer starts rayon's global pool beside numers' own, and keeps
  its floating point warnings.
- Running out of memory in a copy between overlapping arrays is a `MemoryError`, not a panic.
- Subarray dtypes in `array`, `asarray`, `astype`, `promote_types`, `frombuffer`, `fromfile`, `fromiter` and
  `zeros_like` and its kin; `numers::structured::parse_subarray` and `into_subarray` in Rust.
- `array(dtype="c")` splits text into characters, `array(x, "M8[s]")` takes a numers float or bool scalar,
  `dtype("int0")` says the alias was removed, assignment to `S0`/`U0` fields, `putmask` of raw bytes into bools,
  `can_cast` of a record of one subarray of records.
- Strings, raw bytes and records: `dtype=str` in `concatenate`; casts and assignment to `V`; `ones`, `eye`, `nonzero`,
  `count_nonzero`, logical ufuncs and reductions; `tofile` as text; `bytes_` of a `str`; comparison of a number array
  with records raises.
- Times: `gradient`, `clip`, descending `argsort`, assignment of a time to a number, generic `dtype=` of ufuncs.
- `dtype()` of mapping proxies, `(void, fields)`, byte-swapped and instance `ctypes` types and `__numpy_dtype__`;
  field lists take names, not titles; `result_type` does not depend on the order of its arguments.
- `np.rec` arrays iterate as records, `fromrecords` takes nested lists, a record's `flags` are those of its view.
- `a['x'] = value` drops leading axes of length 1 of `value`, and builds nothing as large as `a` for a value that
  is broadcast.
- `numers.testing.assert_array_equal` takes NaT as equal to NaT, `shuffle` works on strings and records, `byteswap`
  on records, and `a.flags` compare by value.
- As in NumPy: `shuffle` of arrays of any dtype; `dtype=`/`signature=` also cast Python floats; `real` and `conj` of
  an array that is not complex give the array itself; `promote_types` returns an argument that already is the result;
  `flags` compare; `assert_array_equal` passes NaT against NaT and works in `float16`; `fromstring` takes `bytes` and
  `tofile(sep=)` writes text files; `matrix_power` takes any exponent; `float16` ufuncs broadcast into `out`;
  `ufunc.types` lists the `long long` loops; scalars are never equal to text, defer to `__array_ufunc__ = None`, can
  be subclassed, make an array of a sequence, and only take the type arguments NumPy's take; `ddof=` with
  `correction=` is an error.
- `var(mean=)` and `std(mean=)` write `out=`, keep the input precision for Python scalar means, divide by the count of
  the input, square integers as NumPy does and refuse `timedelta64`; `conj(out)` broadcasts and refuses unsafe casts;
  `astype(subok=False)` gives an `Array`; huge Python ints compare exactly and overflow as in NumPy; errors from
  `__array__` reach the caller; `__len__`/`__getitem__` objects are sequences; subarray shapes may be lists; `bool`,
  `bytes_` and `void` make arrays of sequences; operators defer to a higher `__array_priority__`; `str_` has a signature.
- `save` writes field names that are not ASCII as NumPy does: Latin-1 in `.npy` format 1.0, else format 3.0.
- `numers.ma` works with records: masks with a `bool` for every field, `mvoid`, `make_mask_descr`, `recordmask`,
  `toflex`/`fromflex`, `flatten_structured_array`, fill values and comparisons field by field, and
  `numers.ma.mrecords`. Reductions, `cumsum`, `round` and `clip` of masked arrays take `out=`, `ma.average` and
  `ma.median` several axes, and `ma.mr_` string directives.
- `array(subok=True)`; `asanyarray` keeps masked and record arrays, and `asarray` makes plain arrays of them;
  `Array.view(cls)` calls `__array_finalize__`; `Array.choose` takes the choices one by one; `Array.flags` has `fnc`,
  `forc`, `behaved`, `carray` and `farray`.
- `loadtxt`, `genfromtxt` and `savetxt` work with strings and times, read `.gz`, `.bz2` and `.xz` files and other
  encodings, and raise NumPy's errors for bad control characters, row widths and arguments; `loadtxt` converters may
  give text and work with structured dtypes. `genfromtxt` takes `unpack` and `encoding="bytes"`.
- Times: `full` turns NaN into NaT; `median`, `percentile`, the `nan*` functions and `diff` work with them.
- The `nan*` functions warn about slices of NaN alone in NumPy's words.
- `histogram` keeps the dtype of its weights; `histogramdd` reads a list as coordinates and checks `bins`.
- `random`: bounds past 64 bits, `shuffle` of strings, `__getstate__` of the bit generators, `out=` that is not
  contiguous raises, and a Python `int` or `bool` from `integers` only for those two as `dtype`.
- A ufunc whose `where` mask or input holds the memory of `out` by way of an exchange protocol copies it first.
- `accumulate` and `reduceat` take `axis=None` for one axis; `may_share_memory` takes `max_work=None`.
- Smaller ones: `ediff1d` messages and casts, `interp` of nothing, `diff(n=0)`, `ones` of `V0`, `unpackbits` with too negative a `count`, `view` of an empty
  array, `astype(subok=)`, `__array_wrap__`, `match` on arrays, `NpzFile.f`, `np.float32(array)`, unbroadcast
  results of `broadcast_arrays` stay writeable.
- `var`, `std`, `nanvar` and `nanstd` take `mean=`; `np.float64(a)`, `np.bool_(a)` and `np.complex128(a)` of an array are
  arrays; `permuted` takes strings, times and records; `nancumsum` and `diff(prepend=, append=)` work with times;
  `iscomplexobj` reads the `dtype` of an object that has one.
- Percentiles, medians and `nanargmin`/`nanargmax` of times are exact and round as NumPy's; `random` raises
  `OverflowError` for a count past `int64`; `histogram(density=True)` with complex weights divides by their complex sum;
  `loadtxt` reads lines of bytes in any `encoding` and refuses a delimiter of more than one character.
- Nothing a caller passes kills Python: sizes past memory raise `MemoryError` or `ValueError` instead of aborting;
  dtype specs, nested lists and `.npy` headers that nest too deep or hold themselves raise instead of overflowing
  the stack; wide float formats raise NumPy's `RuntimeError` instead of panicking; iterating an array reads one item
  at a time, so a view of any size can be iterated. In Rust, `Error::Memory`,
  `Error::Recursion`, `numers::memory` and the `try_` forms of `Array::copy`, `flatten` and `element_bytes`.
- A read-only masked array can no longer be written to; `clip` of a 0-d masked array works and keeps the dtype of the
  data; `@=` works; `numers.copy` returns a plain array unless `subok`; `byteswap` keeps the mask; `asanyarray` checks
  `device`; `ma.apply_along_axis` and `ma.apply_over_axes` raise `AxisError` for an axis that is not there.
- `split`, `diff`, `unique`, `average`, `fix`, `kron`, `gradient`, `diag`, `argwhere`, `ufunc.outer` and the `nan*`
  reductions, given a masked array, use its mask as NumPy does.
- Many differences of `numers.ma` from NumPy that NumPy's own tests found: how masked arrays print, what becomes of the
  fill value, masks shared with the source, `argsort`, `median` with NaN, `allclose` with infinities, the masks of set
  operations, assigning `ma.masked` to a plain array, pickling and copying, and the warnings NumPy gives.
- `numers.save` of a masked array raises instead of dropping the mask. A ufunc called with an object that has its own
  `__array_ufunc__` leaves the call to it.
- `a.dtype` is one object for each dtype, so `a.dtype is b.dtype` holds as in NumPy.
- `numers.asanyarray` keeps a `memmap`; `asarray`, `array`, `ascontiguousarray`, `broadcast_to` and the like give a
  plain `Array` of it, and `resize` refuses it, as NumPy does.
- Warnings and the floating-point error state follow NumPy: `errstate`, `seterr` and `seterrcall` (also `log`, and
  one state per thread or asyncio task), `RuntimeWarning` from casts, matrix products, integer scalar overflow and
  timedelta division, `ComplexWarning` where an imaginary part is dropped, the warnings of the NaN reductions and of
  empty input to `loadtxt` and `genfromtxt`, and NumPy's `DeprecationWarning`s for the names numers has.
- `astype(casting='same_value')` raises for a value that would change.
- `dtype` reads `'3S'` as `S3` in a field list, and `linalg.qr` takes the deprecated modes `'full'` and `'economic'`.
- The same warnings come from casts made through `dtype=`, `out=` and `full`, from accumulations, variances, norms,
  the NaN reductions, rounding and the other matrix products; `einsum` and `vdot` report none, as in NumPy. Casts find
  what they lose in their own pass.
- `tri`, `tril`, `triu` and the triangle indices count a float size or diagonal as NumPy does, and `rot90` takes a
  `k` of any size. A datetime parsing error shows at most 100 characters of the text.
- `linspace` into `float16` no longer rounds its values down to whole numbers.
- `numers.testing` failure messages list where the mismatches are and name `inf` mismatches, as NumPy 2.5 does;
  masked elements are skipped, and `assert_almost_equal` checks the real and imaginary parts apart.
- NEP 13 overrides: the arguments are asked in NumPy's order, `__array_ufunc__ = None` refuses ufuncs, and the
  functions of `numers.strings` can be overridden.
- As in NumPy: `real`/`imag` of any dtype and of big-endian complex arrays, keeping subclasses; `cholesky` gives a
  real diagonal; `fromfile` of a file object reads from its position; `tofile(format=)` must be ASCII; `loadtxt`
  parses `nan(...)`; `arange` takes 0-d arrays and refuses months with days; long datetime years parse;
  `subtract.reduce` of datetimes is a `TypeError`; `count_nonzero(axis=)` of strings; an empty `take` from an empty
  axis; too many index dimensions raise `IndexError`; `argmax`/`argmin` with `keepdims=True` and `out=` over the
  flattened array.

### Licenses

- The notices of the code that numers takes from NumPy, fdlibm and musl, and the licenses of the Rust libraries in
  the wheels, ship with the wheels and the crate. Both declare `MIT AND BSD-3-Clause`.

## [1.1.0] - 2026-12-21

numers 1.1.0 computes with the dtypes that 1.0.0 could only store (strings, dates and times, structured arrays),
adds `numers.strings`, `numers.char`, `numers.rec` and `numers.ma`, and makes many functions faster. Over the
3,261 timings of the README's benchmark that 1.0.0 also had, numers runs at 1.10x NumPy's speed on average (geometric
mean), up from 0.94x; the [README](https://github.com/partum55/numers/blob/main/README.md#benchmarks) has the details.

### Added

- `numers.strings`, every function of `numpy.strings`, computed in the Rust core (`numers::string_ops`): case changes,
  character classes (`isalpha`, `isdigit`, ... with Python 3.13's Unicode tables), `find`, `rfind`, `index`, `count`,
  `startswith`, `endswith`, `strip`, `replace`, `center`, `ljust`, `rjust`, `zfill`, `partition`, `rpartition`,
  `multiply`, `expandtabs`, `slice`, `translate`, `encode` and `decode` (UTF-8, ASCII and Latin-1) and `%`
  formatting. Strings also go through `argmax`, `argmin`, `any`, `all`, the casts to `bool`, the set routines,
  `lexsort`, `partition` and `array_equal`.
- `numers.char`, the legacy `numpy.char`: `numers.strings` plus the whitespace-blind comparisons,
  `compare_chararrays`, `join`, `array`, `asarray` and `chararray` (a plain `Array`). `split`, `rsplit` and
  `splitlines` need object arrays and raise `NotImplementedError`.
- Computing with `datetime64` and `timedelta64`: casts between units and to and from numbers, `bool` and strings;
  arithmetic with NumPy's unit promotion and NaT; comparisons, `min`, `max`, `sort`, `argsort`, `searchsorted`,
  `unique`, `isin` and `array_equal` with NumPy's NaT rules; `sum`, `mean` and `cumsum` of timedeltas; `"now"` and
  `"today"`; `isnat`, `datetime_as_string`,
  `datetime_data` and `arange` of dates; the business-day functions `busday_count`, `busday_offset`, `is_busday`
  and `busdaycalendar` (`numers::busday` in Rust).
- Structured arrays: field views `a["x"]` and `a[["x", "y"]]` that share memory, assignment of records, casts field
  by field, `==` and `!=` of records, `sort`, `argsort` and `partition` with `order=`, and `s["x"]` on record
  scalars. `numers.rec` (`recarray`, `record`, `fromarrays`, `fromrecords`, `fromstring`, `fromfile`, `array`) and
  `numers.lib.recfunctions`.
- Records in `.npy` files, `savetxt` and `loadtxt`, `genfromtxt(names=...)`, and `fromregex`.
- `numers.ma`, masked arrays: `MaskedArray`, `masked`, `nomask` and every public name of `numpy.ma`, on
  `numers::ma::MaskedArray` in the Rust core. Ufuncs carry masks and mask results outside their domain, reductions
  skip masked elements, and indexing, sorting, joining, `dot`, `average`, `median`, `cov` and `corrcoef` follow
  `numpy.ma`. A numers ufunc called with a masked operand hands the call to it through `__numers_ufunc__`.
- `numers.ma.testutils`, the assertions of `numpy.ma.testutils` for masked arrays, and `build_err_msg`,
  `assert_array_compare` and `assert_array_almost_equal_nulp` in `numers.testing`.
- `bench/` times functions of `numers.strings`, dates and times, and masked arrays.

### Changed

- `matmul` (`@`) of a big float matrix that is the transpose of a C-contiguous one (`X.T @ y`, `X.T @ X`) hands
  the original to faer as a transposed view instead of copying `X.T` first: 12x faster for `X.T @ g` with `X` of
  400,000 x 26, and `X.T @ X` faster than NumPy there.
- A matrix times a vector (`X @ v`, `v @ X`, `X.T @ v`, also `matvec` and `vecmat`) of float32 and float64 runs on
  its own kernels on all threads instead of faer's one-thread matrix product: 2x–4x faster for tall matrices
  (`X @ v` with `X` of 400,000 x 26 from 11.5 ms to about 3.5 ms) and 4x for wide ones.
- `sort` of fewer than 32,768 elements whose keys need five radix passes or more (float64, 64-bit integers that
  vary in most of their bits) compares the same keys instead: 1.4x–2.3x faster from 1,500 elements, with the same
  order. `argsort` and arrays of 32-bit keys keep the radix sort, which is faster for them.
- `reduceat` of `add`, `maximum`, `minimum`, `fmax` and `fmin` on real numbers runs one loop for that function, in
  the same order (`maximum` and `minimum` in vector lanes), without a check of floating point errors per element:
  4x faster, as fast as NumPy. Results that are not finite, and zeros from `maximum` and `minimum`, are computed
  again by the checked loop, so the results and warnings are as before.
- `sin`, `cos` and `tan` of float32 below 1.6 million reduce and evaluate as musl's `sinf` and `cosf`, in `f64`
  arithmetic, instead of through the float64 functions; `tan` is their quotient: 2.2x–3x faster, within 1 ULP of
  the float64 result rounded (it differs by 1 ULP for about 3 inputs in 10,000).
- Faster `array`, `asarray` and `fromiter` of Python lists and tuples that hold only `float`, `int` and `bool`
  objects: they are read straight into the array (from about 0.1x of NumPy to 1.8x–3.2x, and 0.75x–1.5x for
  `fromiter`).
- Faster `ufunc.at` and the other single-element loops (`reduceat`, `accumulate` and the like): the operation is
  chosen once per call rather than once per element, float error checks run only for results that are not plain
  numbers, and `at` changes a contiguous array in place without copying it (`add.at` from 0.12x–0.16x to
  0.36x–0.66x).
- `logaddexp`, `logaddexp2` and `float_power`, which call the C library one element at a time, use threads
  from 32,768 elements instead of 131,072: 2x–3.4x faster from 50,000 to 131,072 elements, with the same
  results to the bit.
- `sum` over the first axis (or leading axes) of a contiguous array, with more than one result, adds whole rows
  into the results in turn, as NumPy does, instead of summing each strided column pairwise: 1.7x–7.5x faster
  (`sum(A, axis=0)` of a 316x316 float64 matrix from 0.29x of NumPy's speed to 1.16x, float32 from 0.17x to
  1.12x). float64 and float32 results are now the same bits as NumPy's there.
- `vecdot` of floats uses the dot kernel's vector lanes for vectors of 32 elements or more: 1.2x–2.7x faster.
- `roll`, `fft.fftshift`/`ifftshift`, `tile`, `repeat`, `byteswap`, `put` and `choose` copy whole runs of
  elements, or use typed loads and stores, instead of one `memcpy` call per element: 2x–10x faster (`roll` of
  100,000 floats from 0.11x of NumPy's speed to 0.83x, `byteswap` from 0.07x to 0.63x, `choose` from 0.28x to
  1.1x). `put` into a C-contiguous array and `choose` with up to 8 choices write bytes directly instead of
  going through scalars.
- `real` and `imag` of an array skip the conversion and the import they made on every call: 2.5x faster.
- `argpartition` of numbers selects on one integer per element, the dtype's sort key and the position packed
  together, instead of (position, value) pairs compared NaN-aware: 1.2x–3.8x faster for float32, bool, int32
  and smaller, 1.2x–2.9x for float64 (unchanged for 64-bit integers). The order is the same as before: the same
  comparisons with the same tie-break.
- `correlate` and `convolve` compute the outputs whose window lies inside the longer input one tap at a time
  across blocks of outputs (vector loops, threads for large inputs): 2.4x–5.8x faster. Each output adds the same
  products in the same order as before, so the results are the same bits.
- `cov` and `corrcoef` of real data without weights read the data as float64 once, instead of as complex numbers,
  and multiply the rows with the dot kernel, on threads for large inputs: 1.5x–8.7x faster.
- Integer index arrays (`take`, `put`, `choose`, `ravel_multi_index` and others) are read with one cast instead of
  one scalar per element.
- A list or tuple of numers arrays of one shape (`asarray([x < 0, x >= 0])`) is stacked with one cast per array
  instead of one per element: 1,000x faster at 1,000,000 elements, and `piecewise`, which makes its conditions
  that way, 25x faster.
- Iterating a 1-d array reads its elements directly (7x faster), and `ndenumerate` reads through `a.flat`
  instead of indexing once per element (3x faster).
- `a[i]` and `a[i, j]` with Python ints read the element directly, and numers scalars are made without their
  Python `__new__`: indexing one element is 4x faster (454 ns to about 100 ns), `a.item(i)` 2x.
- `broadcast` makes its iterators only when they are first used: `broadcast(x, y).shape` is 4.5x faster.
  `broadcast_shapes`, `zeros`, `empty` and `reshape` read a tuple shape without a failed integer conversion first:
  2x–3x faster for small arrays.
- Reading one element through `a.flat` and `a.view()` no longer release the GIL.
- `a[m]` and `a[m] = v` with a bool mask skip stretches of the mask that are all false and copy those that are
  all true at once, and `a[m] = v` places few true elements one by one: masks of a range, sorted data or rare
  values select 2x–3x and assign 4x–5x faster at 100,000 elements. Random masks keep their speed.
- Comparisons of `str` arrays compare code points without making a list of them, and `==`/`!=` of strings of
  one width compare their bytes: 6x faster. Sorting, `argsort`, `unique`, `searchsorted` and `isin` of `str` and
  `bytes` arrays order the elements by a number made of their first 16 bytes after the prefix they all share,
  and compare in full only where those are equal: 3x–5.5x faster.
- Faster `shares_memory`: it solves for the strides of both arrays, as NumPy does, instead of listing every element
  (from 0.01x of NumPy to about 0.5x on 100,000 elements and more, whatever the size).
- Faster `isin` for integers, booleans and floats: a bit table over the range of the test values when it is small,
  as NumPy's `kind='table'`, otherwise binary search, without converting each element (from 0.02x–0.04x to 1.2x–2.2x
  for integers).
- Faster `packbits` and `unpackbits` along the last axis of contiguous input, eight bits at a time (from about 0.01x
  and 0.04x to 1.1x–2x).
- Faster Frobenius `linalg.matrix_norm` of float32 and float64 matrices: `sqrt(add.reduce(x * x))` as NumPy computes
  it (from 0.07x–0.19x to 3.6x–19x). Like NumPy, it now overflows to `inf` where the sum of squares does.
- `exp2`, `log2`, `log10`, `expm1`, `log1p`, `sinh`, `cosh`, `arcsinh`, `arccosh` and `arctanh` are computed with
  numers' own vector code instead of the C library's, one element at a time: 1.3x–4.9x faster (`log10` from 0.12x of
  NumPy to 0.44x on 100,000 elements, 1.45x on 1,000,000). Each is within 1 ULP of the exact value, as before, and
  raises the same floating point errors; the last bit can differ from before. float32 goes through float64.
- `cbrt`, `arctan`, `arcsin` and `arccos` are computed with numers' own vector code too: 1.5x–8.6x faster on
  float64 (`arcsin` from 0.07x of NumPy to 0.33x on 100,000 elements, 1.17x on 1,000,000; `cbrt` 1.6x of NumPy on
  1,000,000), 1.3x–4.9x on float32. Each is within 1 ULP of the exact value; float32 results are the float64 ones
  rounded, where NumPy's own float32 versions can be up to 3 ULP off.
- `arctan2` is computed with numers' own vector code too: 4.9x–5.4x faster from 10,000 elements (0.09x of NumPy
  to 0.51x on 100,000, 1.72x on 1,000,000). The rounding error of `y / x` is added back, so each result is within
  1 ULP of the exact value; zeros, infinities and NaN give the C library's results, and no ratio that would
  overflow or divide by 0 is computed, so no spurious warnings.
- `sin`, `cos` and `tan` are computed with numers' own vector code too, with a full argument reduction (Payne and
  Hanek's, in 32-bit pieces so it stays vector code) for inputs from 2^20 pi/2 up, used only in blocks of 256 that
  hold such an input. `sin` and `cos` are 2.5x–7.5x faster (1.7x–6x of NumPy's speed from 1,000 elements on),
  `tan` 1.8x–5.5x; float32 1.4x–4.2x. Each is within 1 ULP of the exact value at every magnitude, including the
  double closest to a multiple of pi/2, where the C library's `cos` is 8 ULP off.
- Every float ufunc that reports floating point errors, unary or binary, is inlined into its vector loop; called through a function
  pointer, a long one such as `sinh` could end up compiled without AVX and FMA.

## [1.0.0] - 2026-12-19

The first stable release of numers 1.x. Since 0.1.7, numers is no longer a layer over NumPy: it is a complete array
library with its own array type, written in Rust and used from both Python and Rust. This sums up what changed
since 0.1.7; [CHANGELOG.md](https://github.com/partum55/numers/blob/main/CHANGELOG.md) lists every change of the
release candidates one by one.

### Highlights

- **numers' own array, `numers.Array`.** It replaces the subclass of `numpy.ndarray` that 0.1 had, with numers' own
  scalars (`numers.float64`) and dtypes (`numers.dtype`). NumPy still takes them: `numpy.asarray(x)` gives a NumPy view
  of the same memory, `numers.asarray(x)` takes a NumPy array without a copy, and numers dtypes work as NumPy dtypes.
- **One Rust core for Python and Rust.** Every array, dtype and function lives in the `numers` crate; the Python module
  only converts arguments. The Rust API is one dynamic `Array` with a runtime `DType`, like NumPy's, and the
  [Rust guide](https://github.com/partum55/numers/blob/main/docs/rust-guide.md) maps NumPy names to it.
- **The array API standard, 2025.12.** SciPy, scikit-learn and other libraries that speak the standard compute with
  numers arrays directly: `__array_namespace__`, `__array_namespace_info__()`, `device=` and DLPack 1.0.
- **Works inside NumPy code.** `__array_ufunc__` and `__array_function__` run NumPy functions called on numers arrays
  in numers, and arrays go between numers, NumPy, PyTorch and others without a copy (buffer protocol,
  `__array_interface__`, DLPack).
- **More of NumPy.** `float16`; computing with strings (`str_`, `bytes_`); `datetime64`, `timedelta64` and structured
  dtypes that can be stored, indexed and exchanged; arrays of up to 64 dimensions; ufunc objects with `reduce`,
  `accumulate`, `reduceat`, `outer` and `at`; the legacy `numpy.random` API with NumPy's streams (`RandomState`,
  `MT19937`, `seed`, `rand`, …); the `numpy.polynomial` classes; all 13 methods of `quantile` and `percentile`;
  `errstate`, print options, `.npy`, `.npz` and text files, `numers.testing`.
- **The same answers as NumPy.** Values, dtypes, warnings, error types and messages follow NumPy 2.5, the same seed
  gives the same random numbers, and complex functions have C99's values at infinities and NaNs. NumPy's own test
  suite passes 29,308 of its 38,185 tests on numers (1.0.0-rc.4, 50 modules).
- **Faster.** Loops are compiled for AVX-512, AVX2 and plain x86-64 and picked at start; arrays from 128K elements
  are split between threads with results that are the same to the bit; `sort`, `argsort` and `unique` use a parallel
  radix sort; reductions, indexing, masks, `fft`, `percentile` and many more were rewritten for speed. Over all 3,261
  timings of the benchmark numers runs at 0.94x NumPy's speed on average (geometric mean) and is faster on 1,420 of
  them; the [README](https://github.com/partum55/numers/blob/main/README.md#benchmarks) shows where it is faster and where it is slower.

### Upgrading from 0.1

- **Breaking:** arrays are `numers.Array`, not `numpy.ndarray`, so `isinstance(x, numpy.ndarray)` is false. Pass
  them to code that needs a NumPy array with `numpy.asarray(x)`; it does not copy.
- **Breaking:** a function numers does not have raises `AttributeError`; 0.1 called NumPy for it.
  [COMPATIBILITY.md](https://github.com/partum55/numers/blob/main/COMPATIBILITY.md) lists what is missing.
- **Breaking:** NumPy is no longer a dependency. Install `numers[numpy]` to exchange arrays with it.
- **Breaking, Rust:** the generic `Array<T>` is replaced by one dynamic `Array` with a runtime `DType`; `Error`,
  `DType` and `Scalar` have more variants.

### Not yet supported

Computing with `datetime64`, `timedelta64` and structured dtypes (they can be stored, indexed and moved),
`numpy.strings`, `numpy.char` and `numpy.ma` raise `NotImplementedError`. The object dtype, `StringDType` and
non-native byte order are not planned.

### Since 1.0.0-rc.4

#### Added

- The array API standard, version 2025.12: `__array_api_version__`, `__array_namespace_info__()`, `device=` for every
  function that makes an array, and a `ValueError` for an unsupported `api_version`. SciPy and scikit-learn compute with
  numers arrays through it.
- `var`, `std`, `nanvar` and `nanstd` take a `ddof` that is not a whole number; in Rust `ReduceOptions::ddof` is an `f64`.
- `fftfreq` and `rfftfreq` take `dtype=`; `finfo` and `iinfo` take arrays.
- Computing with strings (`str_` and `bytes_`): casts to and from numbers, comparisons, joining with `+`, `sort`,
  `argsort`, `searchsorted` and `unique`.
- `numers.ndarray`, a second name of `numers.Array` (the same class; `isinstance(x, numpy.ndarray)` is still `False`).
- Type stubs (`.pyi`) and `py.typed`, so that mypy, pyright and IDEs see every name, the ufuncs included. They are
  generated by `tools/gen_stubs.py`.
- Docstrings for the ufuncs, the functions and the `Array` methods that had none: one sentence and the link to NumPy's
  page.
- `bench/` times strings too: sorting, searching, comparing, joining and casts.

#### Changed

- A name that NumPy does not have raises the usual `module 'numers' has no attribute ...`; only NumPy's names that
  numers lacks say `is not implemented yet`.
- `linalg.eig` and `linalg.eigvals` always give complex arrays, as NumPy does since 2.5 and the standard asks.
- Faster: `diff`, `ediff1d`, `modf` of contiguous float arrays, transforms whose length is a power of two up to 1024,
  and calls on small arrays that looked up the thread pool without using it.
- Faster: calls on fewer than 4096 elements and calls that make a view keep the GIL; copies of transposed arrays go in
  tiles and on threads; large `full` and `ones` fill on threads.
- Faster `sort`, `argsort` and `unique` (with `unique_all`, `unique_counts`, `unique_inverse`, `unique_values`) of
  booleans, integers and floats: a radix sort by keys that order as the values do, on threads from 65,536 elements.
  They were 2 to 12 times slower than NumPy. Now `argsort` from about 100,000 elements, `sort` from about 1M,
  `unique` of integers, `unique_all` and `unique_inverse` match or beat NumPy; a float `sort` of 1,000 to 10,000
  elements is still 2 to 3 times slower than NumPy's AVX-512 sort.
  Every kind of `argsort` now gives the stable order, which is one of the orders NumPy's quicksort and heapsort may
  give, and `sort(kind="stable")` keeps the order of `0.0` and `-0.0` and of NaNs as NumPy does.

#### Fixed

- `diff` and `ediff1d` subtract with the ufunc, as NumPy does, so an overflow warns (or raises) as
  "overflow encountered in subtract".
- A Python `int` past `uint64` is a float next to floats and compares with any integer, instead of an `OverflowError`.
- Complex `exp`, `sqrt`, `sin`, `cos`, `tan`, their hyperbolic and inverse forms and `reciprocal` have C99's values at
  infinities, NaNs, zeros and where a part overflows; many were NaN.
- `var` and `std` with `ddof` equal to or above the number of elements give infinity, as NumPy, not NaN.
- `device=` refuses anything but `"cpu"` where it was ignored.
- A boolean mask without elements selects nothing, whatever the length of the axis.
- `trace` of a complex array takes an integer `dtype=`.

## [1.0.0-rc.4] - 2026-12-19

### Added

- The dtypes `str_`, `bytes_`, `datetime64`, `timedelta64`, `void` and structured dtypes: arrays of them can be
  created, copied, indexed, joined, reshaped, printed, pickled and exchanged with NumPy. Computing with them (casts to
  numbers, comparisons, ufuncs, sorting, fields) is not there yet and raises `NotImplementedError`.
- `exceptions.DTypePromotionError`.
- `bench/`: the benchmark against NumPy over every shared function (`bench/readme.py`, `bench/charts.py`).

### Changed

- Faster, with the same results (bit for bit where NumPy's own order is known): `take`, `take_along_axis` and
  fancy indexing; `max`, `min`, `argmax`, `argmin`, `nanmax`, `nanmin`, `maximum.reduce`; the `fft` family (mixed-radix
  plans, cached); `percentile`, `quantile`, `median` and their `nan*` forms (selection instead of sorting); boolean masks,
  `putmask`, `place`, `compress`; `histogram`, `histogram_bin_edges`, `frexp`, `ldexp`, `pad`, `clip`, `full`, `copy`;
  `sum`, `mean`, `var`, `std` and their `nan*` forms; the float ufuncs, whose error checks no longer stop vectorization;
  `any`, `all`, integer `arange`, `insert`, `delete`, and the 1-D `dot`, `vdot`, `inner`, `linalg.norm` and
  `linalg.vector_norm`.
- New ufunc results are not cleared before the loop writes them.
- `a ** 2`, `a ** -1` and `a ** 0.5` on float and complex arrays call `square`, `reciprocal` and `sqrt`, as NumPy does,
  so their warnings name the same ufunc.
- Float 1-D `dot`, `vdot`, `inner` and `linalg.norm` sum in 32 lanes: far more accurate on long vectors than the single
  running sum before, and within rounding of NumPy's BLAS rather than equal to it.
- **Breaking, Rust:** `DType`, `Scalar`, `Error` and `IndexOutput` have new variants, `DType::is_numeric` is true for
  numbers and booleans only, and `Scalar::to_c128` returns an `Option`.

### Fixed

- `genfromtxt(dtype=None)` infers bool, int64, float64 or complex128 per column as NumPy does, and raises
  `NotImplementedError` where NumPy would return a structured array; it returned float64.
- `a[0] = [[1, 2]]` on a 2-d array raises NumPy's `ValueError`; nested lists deeper than the target were accepted.
- `sum`, `mean`, `var`, `std` and their `nan*` forms of contiguous arrays over 8192 elements could differ from NumPy in
  the last bit; NumPy sums the whole array pairwise when it needs no cast.
- Underflow is reported as the processor reports it: for tiny inexact products, quotients and powers, including those
  that round to zero, and never for tiny sums. `reciprocal` of a subnormal reports overflow, not division by zero.
- `arange` of a small integer dtype wraps past its range as NumPy does; it raised `TypeError`.
- float32 `histogram` bin edges and `density=True` could differ from NumPy in the last bit.
- `histogramdd` with too many bins raises.
- `resize` gives NumPy's errors on Python 3.14.
- `view` to a smaller dtype whose size does not divide the old one raises.
- Complex fields of NumPy records whose size is no multiple of the field's are copied, not misread.

## [1.0.0-rc.3] - 2026-12-18

### Added

- `numers.__version__`.
- NumPy's methods and attributes on scalars: `a.mean().round(2)`, `.astype()`, `.reshape()` and the rest.
- dtype attributes `num`, `names`, `fields`, `isnative`, `base`, `shape`, `newbyteorder` and others.
- The classes `Polynomial`, `Chebyshev`, `Legendre`, `Laguerre`, `Hermite` and `HermiteE`, the remaining
  `numpy.polynomial` functions, `polyutils`, complex fits and `exceptions.RankWarning`.
- `reduce`, `accumulate` and `reduceat` for every binary ufunc except `ldexp`; `identity`, `types`, `ntypes`,
  `signature` and `resolve_dtypes`.
- `matmul`, `divmod`, `frexp`, `modf`, `ldexp`, `vecdot`, `matvec` and `vecmat` are ufuncs, with `out=`, `dtype=` and
  `casting=`.
- `dtype=`, `out=`, `where=` and `initial=` for the `nan*` functions, and `out=` for `ptp`.
- Parameters of popular functions: `unique(axis=, equal_nan=)`, `median` and `nanmedian` along several axes and with
  `out=`, `take(mode=, out=)`, array endpoints and `axis=` for `linspace`, `logspace` and `geomspace`, all modes of
  `pad`, `vectorize(signature=, excluded=, cache=)`, `qr(mode='raw')`, `cross(axisa=, axisb=, axisc=)`,
  `matrix_rank(rtol=)`, `formatter=` in print options, and `converters=` and `quotechar=` for text files.
- `einsum` broadcasts labels of length 1, and `average` takes weights of several dimensions.
- `__array_ufunc__` and `__array_function__`: NumPy functions called on numers arrays run in numers.
- Integer input for `floor`, `ceil`, `trunc`, `rint`, `isnan`, `isinf`, `isfinite` and `reciprocal`.

### Changed

- `np.ones(3) + numers_array` gives a numers array; it was a NumPy array.
- Errors have NumPy's types and messages where they said only `invalid value`.
- **Breaking, Rust:** `Error::IndexOutOfRange` has an `axis`, `LoadTxt` a `quotechar` and `PrintOptions` a `formatter`;
  many `InvalidValue` and `ShapeMismatch` errors are now `Value`, `Type`, `Index` or `LinAlg`.

### Fixed

- `var` and `std` with `axis=()`, and reductions and `argsort` of 0-d arrays along axis 0 or -1.
- `choose` on 0-d arrays, and `clip` of float16 with both bounds.
- Comparing int64 with uint64 arrays, `vecmat` of complex vectors (it conjugates them), and powers of complex zero.
- `power.outer` with negative integer exponents raises; it gave 0.
- `svd` of an empty matrix gives identities, and `vectorize` passes `excluded` arguments through unchanged.
- `clip`, `where`, `trace` and `norm` of float16 arrays.

## [1.0.0-rc.2] - 2026-12-18

### Added

- Names NumPy code uses often: `int_`, `uint`, `True_`, `False_`, `s_`, `index_exp`, `r_`, `c_`, `mgrid`, `ogrid`,
  `bincount`, `block`, `piecewise`, `broadcast`, `broadcast_shapes`, `astype`, `asfortranarray`, `require`, `poly1d`,
  `mask_indices`, `asarray_chkfinite`, `typecodes`, `common_type`, `min_scalar_type`, `shares_memory`,
  `may_share_memory`, `show_config` and `show_runtime`.
- `from_dlpack`, which takes arrays from other libraries without a copy.
- `Array.flat`, `Array.resize`, `Array.byteswap`, `Array.device` and `Array.to_device`; `view` and `round` on scalars.
- `sort(stable=)`, `argsort(stable=, descending=)`, `concatenate` and `stack` with `out=`, `dtype=` and `casting=`,
  `trim_zeros(axis=)`, `array(ndmax=)`, and `out=` for `fft`, `frexp`, `ldexp`, `modf` and `median`.
- All 13 methods of `quantile` and `percentile`, with `weights=` and `out=`.

### Fixed

- `can_cast` takes NumPy arrays.

## [1.0.0-rc.1] - 2026-12-18

numers is now a complete array library of its own: one Rust core with its own array type, used from both
Rust and Python.

### Changed

- **Breaking:** arrays are `numers.Array`, numers' own type, where 0.1 had a subclass of `numpy.ndarray`.
  `numpy.asarray(x)` gives a NumPy view of the same memory, and `numers.asarray(x)` takes a NumPy array
  without a copy.
- **Breaking:** scalars and dtypes are numers' own (`numers.float64`, `numers.dtype`). NumPy accepts them as dtypes.
- **Breaking:** a function numers does not have raises `AttributeError`; 0.1 called NumPy for it.
  [COMPATIBILITY.md](COMPATIBILITY.md) lists what is missing.
- **Breaking, Rust:** the crate has one dynamic `Array` with a runtime `DType`, which replaces the generic
  `Array<T>`. The [Rust guide](docs/rust-guide.md) maps NumPy names to the new API.
- NumPy is an optional dependency of the Python package.

### Added

- `float16`, with `numers::f16` in Rust.
- Arrays of up to 64 dimensions.
- Ufunc objects with `reduce`, `accumulate`, `outer` and `at`; `errstate` and print options.
- The legacy `numpy.random` API with NumPy's streams: `RandomState`, `MT19937`, `seed`, `rand`, `randn`, `randint`
  and the distributions; `Generator` runs on `PCG64` or `MT19937`.
- `finfo`, `iinfo` and `dtype(metadata=)`.
- `.npy`, `.npz` and text files, `numers.polynomial` functions and `numers.testing` in the Rust core.
- DLPack 1.0 export and `__array_namespace__`.
- A [Rust guide](docs/rust-guide.md) and eight runnable examples.

### Fixed

- `Array::new` refuses layouts larger than `isize::MAX` bytes; some of them reached outside the buffer.
- `float16` mixed with a wider dtype in a ufunc is no longer read as 0.

## [0.1.7] - 2026-12-16

### Added

- Every public NumPy function that is not legacy now runs in Rust: 432 in all, from math
  ufuncs, NaN reductions, array creation, shapes, joins and splits, indexing and casting,
  statistics and sets, to linalg, complex numbers, FFT and `random.default_rng`
  ([#10](https://github.com/partum55/numers/pull/10)–[#19](https://github.com/partum55/numers/pull/19)).

### Fixed

- The Windows wheel builds again: `ldexp` and `frexp` on float32 no longer need `ldexpf`
  and `frexpf`, which MSVC does not export.
- `copy`, `astype` and `asarray` keep Fortran order where NumPy does, so `median`,
  `count_nonzero` and stable `sort` give arrays in the same order as NumPy again.
- `ptp` of floats with NaN runs in Rust instead of going back to NumPy.
- `gradient` with coordinates no longer warns about an overflow that did not happen.
- `einsum`, `kron`, `tensordot` and other linalg functions no longer crash on large
  inputs: they made their result while the GIL was released.
- On Windows, `numpy.int32` arrays (C `long` there) run in Rust next to other types,
  and `frexp` and `spacing` of inf and NaN give what NumPy gives there.
- Everything NumPy's own test suite found ([#26](https://github.com/partum55/numers/pull/26),
  [#27](https://github.com/partum55/numers/pull/27), [#28](https://github.com/partum55/numers/pull/28)):
  `take_along_axis` and `put_along_axis` along any axis but the last touched only part
  of the array; Python numbers counted as 0 in `select`, `putmask`, `put` and the index
  functions; a non-native byte order in `dtype=` was dropped; lists are read with the
  dtype asked for, so big uint64 values stay exact and out-of-range ones raise;
  `einsum_path` gives NumPy's paths; `einsum` and the `*_like` functions lay results out
  as NumPy does.

## [0.1.6] - 2026-12-15

### Changed

- Elementwise math runs on threads from 128K elements, and the benchmarks and README
  show it ([#2](https://github.com/partum55/numers/pull/2), [#3](https://github.com/partum55/numers/pull/3)).

## [0.1.5] - 2026-12-15

### Added

- Logo, benchmark charts and a benchmark anyone can rerun ([#1](https://github.com/partum55/numers/pull/1)).

## [0.1.0] - 2026-12-15

### Added

- First release on PyPI and crates.io.

[Unreleased]: https://github.com/partum55/numers/compare/v2.4.0...HEAD
[2.4.0]: https://github.com/partum55/numers/compare/v2.3.1...v2.4.0
[2.3.1]: https://github.com/partum55/numers/compare/v2.3.0...v2.3.1
[2.3.0]: https://github.com/partum55/numers/compare/v2.2.0...v2.3.0
[2.2.0]: https://github.com/partum55/numers/compare/v2.1.0...v2.2.0
[2.1.0]: https://github.com/partum55/numers/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/partum55/numers/compare/v1.1.0...v2.0.0
[1.1.0]: https://github.com/partum55/numers/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/partum55/numers/compare/v1.0.0-rc.4...v1.0.0
[1.0.0-rc.4]: https://github.com/partum55/numers/compare/v1.0.0-rc.3...v1.0.0-rc.4
[1.0.0-rc.3]: https://github.com/partum55/numers/compare/v1.0.0-rc.2...v1.0.0-rc.3
[1.0.0-rc.2]: https://github.com/partum55/numers/compare/v1.0.0-rc.1...v1.0.0-rc.2
[1.0.0-rc.1]: https://github.com/partum55/numers/compare/v0.1.7...v1.0.0-rc.1
[0.1.7]: https://github.com/partum55/numers/compare/v0.1.6...v0.1.7
[0.1.6]: https://github.com/partum55/numers/compare/v0.1.5...v0.1.6
[0.1.5]: https://github.com/partum55/numers/compare/v0.1.0...v0.1.5
[0.1.0]: https://github.com/partum55/numers/releases/tag/v0.1.0
