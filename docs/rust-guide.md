# numers for Rust

`numers` is NumPy 2.x as a Rust library. It has the same array model, the same dtypes and
promotion rules, and the same results, without Python. This guide covers what you need to use
it: the array type, errors, floating-point warnings, threads, and where each NumPy function
lives.

Every section is backed by a runnable example in
[`crates/numers/examples`](../crates/numers/examples). Run one with:

```bash
cargo run -p numers --example arrays
```

| Example | What it shows |
| --- | --- |
| [`arrays`](../crates/numers/examples/arrays.rs) | creating arrays, dtypes, scalars, casting, printing |
| [`views`](../crates/numers/examples/views.rs) | views, slicing, indexing, broadcasting, joining |
| [`ufuncs`](../crates/numers/examples/ufuncs.rs) | elementwise math, reductions, `ErrState` |
| [`linalg`](../crates/numers/examples/linalg.rs) | `matmul`, `solve`, `inv`, `eigh`, `svd`, `lstsq` |
| [`fft`](../crates/numers/examples/fft.rs) | `rfft`, frequencies, round trips |
| [`random`](../crates/numers/examples/random.rs) | `Generator` and `Pcg64`, matching NumPy draw for draw |
| [`io`](../crates/numers/examples/io.rs) | `.npy`, `.npz` and text files |
| [`float16`](../crates/numers/examples/float16.rs) | half-precision arrays |

The API reference with every function is on [docs.rs](https://docs.rs/numers).

Three cargo features, all on by default, can be turned off for a smaller and faster build:
`io` (`.npy` and `.npz` files and memory maps; text and raw binary files stay), `ma` (masked
arrays) and `random`. To keep only one of them:

```bash
cargo add numers --no-default-features --features random
```

## The core model

### One array type

There is one array type, [`Array`](https://docs.rs/numers/latest/numers/struct.Array.html). It
is not generic: the element type is a runtime value, a `DType`, as in NumPy. An `Array` of
`f64` and an `Array` of `i32` have the same Rust type, so one function can take either.

```rust
use numers::{Array, DType, Order, Scalar};

let a = Array::from_vec(vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
assert_eq!(a.dtype(), DType::F64);
assert_eq!(a.shape(), &[2, 3]);

let z = Array::zeros(DType::I32, &[2, 2], Order::C)?;
assert_eq!(z.get_scalar(&[1, 1])?, Scalar::I32(0));
# Ok::<(), numers::Error>(())
```

When you know the element type, you get typed data back with `to_vec::<T>()` (any layout,
copies) or `as_slice::<T>()` (contiguous arrays only, no copy). Both return `None` if `T` is
not the array's dtype.

### DType

`DType` is NumPy's dtype: `Bool`, `I8` to `I64`, `U8` to `U64`, `F16`, `F32`, `F64`, `C64` and
`C128` (complex of two `f32` or two `f64`). The Rust element types are `bool` stored as
`RawBool`, the integer types, `numers::f16`, `f32`, `f64` and `numers::Complex<f32>` or
`Complex<f64>`. Their trait is `Item`, which maps each type to its dtype; it is sealed.

Mixing dtypes follows NumPy 2:

- `promote_types(a, b)` is `np.promote_types`: `I32` and `F32` give `F64`, `U8` and `I8` give
  `I16`.
- `result_type` takes operands, so it can apply NEP 50: a plain Rust number next to an array
  (`Operand::Float(1.0)` next to an `F32` array) does not widen the array's dtype.
- `can_cast(from, to, Casting::Safe)` is `np.can_cast`.
- `a.astype(dtype)` makes a cast copy.

### Scalar

A `Scalar` is one typed value, such as `Scalar::F64(2.5)` or `Scalar::I8(-3)`. It is what you
read and write one element at a time (`get_scalar`, `set_scalar`, `item_flat`), what 0-d results
hold, and how you pass a typed value to functions such as `Array::full` or `create::arange`.

### Strides, storage and views

An array is a window on a block of memory, `Storage`, shared through an `Arc`. The array keeps
an offset into it, a shape, and strides **in bytes**, as NumPy's `ndarray.strides`. A
contiguous 3×4 array of `i64` has strides `[32, 8]`.

Most shape operations change only the window, so they are views and copy nothing:

- `a.t()`, `a.permute(&axes)`, `a.transpose(None)`, `a.swapaxes(0, 1)`;
- `a.reshape(&shape)` (it returns `None` when the data is not contiguous; `shape::reshape`
  copies in that case);
- `a.slice(axis, start, step, len)` and basic indexing with `a.get(&[IndexItem::Slice { .. }])`;
- `a.broadcast_to(&shape)`, which uses stride 0 along the stretched axes;
- `a.squeeze(..)`, `a.expand_dims(..)`, `a.view_as(dtype)`.

`a.shares_storage(&b)` tells you whether two arrays use the same memory. Cloning an `Array` is
cheap: it is another view of the same storage. For an independent copy, use `a.copy(Order::C)`.

### Writing

A write needs the memory to itself, so that a slice taken with `as_slice` cannot change under its
reader. `set_scalar`, `Array::set` and the other writing methods take `&mut self`, and functions
that write into an array of yours (`out=` arguments, `copyto`, `put`, `Ufunc::at`, ...) take an
`ArrayMut`, which `a.writer()` gives. Both fail with `Error::Shared` while a view, a clone or an
export uses the memory:

```rust
use numers::{Array, Error, Scalar, manip};

let mut a = Array::from_vec(vec![1.0_f64, 2.0, 3.0], &[3])?;
a.set_scalar(&[0], Scalar::F64(9.0))?;
let view = a.slice(0, 1, 1, 2)?;
assert_eq!(a.set_scalar(&[0], Scalar::F64(0.0)), Err(Error::Shared));

// SAFETY: nothing borrows elements of this memory, and no other thread uses it.
let through_the_view = unsafe { view.writer_shared() };
manip::copyto_scalar(through_the_view, Scalar::F64(7.0), numers::Casting::SameKind, None)?;
assert_eq!(a.to_vec::<f64>(), Some(vec![9.0, 7.0, 7.0]));
# Ok::<(), numers::Error>(())
```

`writer_shared` is NumPy's behaviour: the write reaches every view. It is `unsafe` because you
promise what `writer` checks: while you write, no reference into this memory is alive and no other
thread reads or writes the elements written. A memory-mapped file that is opened twice gives two
arrays that share bytes without knowing it; keep slices of one away from writes to the other.

A read-only array (`set_read_only`) refuses writes with `Error::ReadOnly`.

Indexing follows NumPy's rules. `Array::get` takes a list of `IndexItem`s (`Int`, `Slice`,
`NewAxis`, `Ellipsis`, `BoolMask`, `IntArray`) and returns an `IndexOutput`: an array, or a
`Scalar` when every axis was indexed by an integer. Basic indexing gives views, boolean and
fancy indexing give copies. `Array::set` is `a[key] = value`. See the
[`views`](../crates/numers/examples/views.rs) example.

Arrays have up to 64 dimensions (`MAX_NDIM`).

### Functions and methods

The NumPy namespace is split into modules by topic. Functions take `&Array` and return a new
`Array` wrapped in `Result`. NumPy's keyword arguments are positional arguments or an options
struct with `Default` (for example `ReduceOptions`, `LoadTxt`, `SaveTxt`, `PrintOptions`):

```rust
use numers::reduce::{ReduceOptions, Reduction, reduce, reduce_with};
use numers::{Array, DType, Scalar};

let a = Array::from_vec(vec![1_i8, 2, 3], &[3])?;
// np.sum(a)
let s = reduce(&a, Reduction::Sum, None, false, 0)?;
assert_eq!(s.get_scalar(&[])?, Scalar::I64(6));
// np.sum(a, dtype=np.int64, initial=100)
let opts = ReduceOptions { dtype: Some(DType::I64), initial: Some(Scalar::I64(100)), ..Default::default() };
let s = reduce_with(&a, Reduction::Sum, None, opts)?;
assert_eq!(s.get_scalar(&[])?, Scalar::I64(106));
# Ok::<(), numers::Error>(())
```

Ufuncs are values of the `Ufunc` enum, called with `ufunc::call`. Operands are `Arg::Array`,
or `Arg::Int` and `Arg::Float` for plain numbers, which follow NEP 50 like Python numbers do.
The result is in `Done::array`:

```rust
use numers::ufunc::{Arg, Ufunc, call};
use numers::{Array, DType};

let a = Array::from_vec(vec![1_i8, 2, 3], &[3])?;
let b = call(Ufunc::Add, &[Arg::Array(&a), Arg::Int(1)], None)?.array; // a + 1
assert_eq!(b.dtype(), DType::I8);
assert_eq!(b.to_vec::<i8>(), Some(vec![2, 3, 4]));
# Ok::<(), numers::Error>(())
```

The third argument is `out=`. `ufunc::call_with` adds `where=` and `casting=`.

`+`, `-`, `*`, `/` and unary `-` work on `&Array`, with broadcasting and promotion as above. An
operator cannot return a `Result`: as in `ndarray`, it panics on shapes that cannot be broadcast,
and on every other error of the ufunc. Use `call` to get the error.

```rust
use numers::Array;

let a = Array::from_vec(vec![1.0_f64, 2.0], &[2])?;
assert_eq!((-&(&a + &a)).to_vec::<f64>(), Some(vec![-2.0, -4.0]));
# Ok::<(), numers::Error>(())
```

## faer matrices

With the `faer` feature, a 2-d array of `f32`, `f64`, `Complex<f32>` or `Complex<f64>` is a matrix
of [faer](https://docs.rs/faer) 0.24 without a copy, whatever its strides: `a.as_faer::<T>()` gives
a `MatRef`, and `a.writer()?.into_faer_mut::<T>()` a `MatMut`, which refuses elements that share
memory. A faer result goes into an array through the latter:

```bash
cargo add numers --features faer
cargo add faer@0.24
```

```rust
use numers::{Array, DType, Order};

let a = Array::from_vec(vec![1.0_f64, 2.0, 3.0, 4.0], &[2, 2])?;
let product = a.as_faer::<f64>()? * a.t().as_faer::<f64>()?;
let mut out = Array::zeros(DType::F64, &[2, 2], Order::C)?;
out.writer()?.into_faer_mut::<f64>()?.copy_from(&product);
assert_eq!(out.to_vec::<f64>(), Some(vec![5.0, 11.0, 11.0, 25.0]));
# Ok::<(), numers::Error>(())
```

## Errors

Everything that can fail returns `numers::Result<T>`, whose error is `numers::Error`. It
implements `std::error::Error`, so `?` works in functions that return
`Result<_, Box<dyn std::error::Error>>`. The variants say what went wrong in NumPy's terms:

| `Error` | NumPy raises |
| --- | --- |
| `ShapeMismatch` | `ValueError: operands could not be broadcast together` |
| `AxisOutOfRange` | `AxisError` |
| `IndexOutOfRange` | `IndexError` |
| `Singular`, `NotPositiveDefinite`, `NoConvergence` | `LinAlgError` |
| `CastError`, `IncompatibleDType`, `UnsupportedDType` | `TypeError` (`UFuncTypeError`, casting errors) |
| `FloatingPointError` | `FloatingPointError` (under `errstate(...='raise')`) |
| `ReadOnly` | `ValueError: assignment destination is read-only` |
| `Shared` | `ValueError: cannot resize an array that references or is referenced by another object` |
| `InvalidValue` | `ValueError` for an argument out of its domain |
| `Io` | `OSError` or a format error |

`Error` is `#[non_exhaustive]`: keep a wildcard arm when you match on it.

Two I/O functions have their own error types: `write_npy` returns `std::io::Result`, and
`read_npy` returns `NpyError`, which says why a file is not a `.npy` file NumPy wrote. Both
implement `std::error::Error`.

## Floating-point errors

NumPy does not fail on `1 / 0`: it returns `inf` and prints
`RuntimeWarning: divide by zero encountered in divide`. numers does the same, and lets you
choose per kind of error (`divide`, `over`, `under`, `invalid`) what happens, as
`np.errstate` and `np.seterr` do.

The state is an `ErrState`, one `ErrAction` per kind: `Ignore`, `Warn`, `Raise`, `Print` or
`Call`. The default is NumPy's: warn on everything except underflow, which is ignored.

| NumPy | numers |
| --- | --- |
| `with np.errstate(divide="raise"):` | `with_errstate(ErrState { divide: ErrAction::Raise, ..ErrState::default() }, \|\| ...)` |
| `np.seterr(...)` | `set_err(state)` (returns the old state) |
| `np.geterr()` | `get_err()` |
| catching warnings | `capture_events(\|\| ...)` returns the result and the `FpEvent`s |

- `Warn` and `Print` write the message to stderr, unless you are inside `capture_events`, which
  collects them as `FpEvent { flags, action, op, message }` instead.
- `Raise` turns the event into `Err(Error::FloatingPointError(flags))`.
- `with_errstate` restores the previous state when the closure returns, even if it panics.

The state is thread-local, like NumPy's. Work that numers splits across its own threads
reports its errors on the thread that called it, so your `errstate` applies to it.

```rust
use numers::ufunc::{Arg, Ufunc, call};
use numers::{Array, ErrAction, ErrState, Error, capture_events, with_errstate};

let zero = Array::from_vec(vec![0.0_f64], &[1])?;
let (r, events) = capture_events(|| call(Ufunc::Divide, &[Arg::Float(1.0), Arg::Array(&zero)], None));
assert!(r.is_ok());
assert_eq!(events[0].message, "divide by zero encountered in divide");

let raise = ErrState { divide: ErrAction::Raise, ..ErrState::default() };
let r = with_errstate(raise, || call(Ufunc::Divide, &[Arg::Float(1.0), Arg::Array(&zero)], None));
assert!(matches!(r, Err(Error::FloatingPointError(_))));
# Ok::<(), numers::Error>(())
```

Integer division by zero and integer overflow in ufuncs give NumPy's results and set
`Done::failed`, so you can check for them.

## Threads

- **Inside numers.** Long loops (elementwise math from about 128K elements, large matrix
  products) run on a pool of threads. Results are the same as on one thread, to the bit. The
  pool has one thread per logical processor. A matrix product, a decomposition and `a[indices]`
  use one per physical core, because two threads of one core slow each other down there. Set
  `NUMERS_NUM_THREADS` to have that many threads for everything, or to `1` for none. The
  variable is read once, at the first parallel call.
- **Your threads.** `Array` is `Send + Sync`, so you can send arrays to other threads and read
  them from several threads at once. Safe writes need an array that no one else holds (see
  [Writing](#writing)). To write parts of one array from several threads, make views that do not
  overlap (`may_overlap` checks) and write them with the `unsafe` `writer_shared`.
- **One pool for your library.** `numers::threads::install(|| ...)` runs a closure on numers'
  pool, so rayon work inside it starts no second pool; without a pool it runs on your thread.
  Thread-local state is then the pool thread's, and `linalg` takes one thread per call inside it.
- **Thread-local state.** The floating-point `ErrState` and the print options are per thread,
  as in NumPy. A new thread starts with the defaults.
- **Random numbers.** A `Generator` is not shared. Give each thread its own with
  `Generator::spawn(n)`, which makes independent streams as NumPy's `spawn` does.

## Printing

`array_str(&a, &opts)` is `str(a)`, `array_repr(&a, &opts)` is `repr(a)`, and `array2string`
takes NumPy's separator and prefix. `get_printoptions()` gives the current thread's options;
`set_printoptions` and `with_printoptions` change them, as `np.set_printoptions` and
`np.printoptions` do.

```rust
use numers::{Array, array_repr, array_str, get_printoptions};

let a = Array::from_vec(vec![1.0_f64, 2.5, 3.0], &[3])?;
assert_eq!(array_str(&a, &get_printoptions()), "[1.  2.5 3. ]");
assert_eq!(array_repr(&a, &get_printoptions()), "array([1. , 2.5, 3. ])");
# Ok::<(), numers::Error>(())
```

## In a Python extension module

The `numers-pyo3` crate passes the arrays of the Python package numers to a [PyO3](https://pyo3.rs) module of your
own and back, without copying. `Arg` takes anything that `numers.asarray` takes, as a read-only `Array`; `guard` runs a
computation under `numers.errstate` and raises its errors as numers does; `to_python` gives the result to Python.

```rust,ignore
#[pyfunction]
fn solve<'py>(py: Python<'py>, a: Arg, b: Arg) -> PyResult<Bound<'py, PyAny>> {
    let x = guard(py, "solve", || linalg::solve(&a.0, &b.0))?;
    to_python(py, x)
}
```

An `Arg` is on Python's memory, as any buffer is: Python code must not write the object while a slice of it is
borrowed. Keep the GIL, and call no Python, while you hold one.

## From NumPy to numers

The common functions, with `use numers::*` for the names at the top level. Module paths are
under `numers::`.

### Arrays

| NumPy | numers |
| --- | --- |
| `np.array([[1., 2.], [3., 4.]])` | `Array::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2])` |
| `np.array(["apple", "fig"])` | `Array::from_strs(&["apple", "fig"], &[2])` (see `strings`) |
| `np.zeros`, `np.ones`, `np.empty`, `np.full` | `Array::zeros`, `ones`, `empty`, `full(dtype, shape, value, order)` |
| `np.zeros_like` and the other `*_like` | `create::zeros_like`, `ones_like`, `empty_like`, `full_like` |
| `np.arange(0, 10, 2)` | `create::arange(Scalar::I64(0), Scalar::I64(10), Scalar::I64(2), None)` |
| `np.linspace`, `logspace`, `geomspace` | `create::linspace`, `logspace`, `geomspace` |
| `np.eye`, `identity`, `diag`, `tril`, `triu` | `create::eye`, `identity`, `diag`, `tril`, `triu` |
| `np.meshgrid`, `np.indices` | `create::meshgrid`, `indices` |
| `a.shape`, `a.ndim`, `a.size`, `a.dtype` | `a.shape()`, `a.ndim()`, `a.len()`, `a.dtype()` |
| `a[1, 2]` | `a.get_scalar(&[1, 2])` |
| `a[1:, ::2]`, `a[mask]`, `a[[0, 2]]` | `a.get(&[IndexItem::Slice { .. }, ...])` |
| `a[key] = v` | `a.set(&key, IndexValue::Scalar(..))` |
| `a.astype(np.int64)` | `a.astype(DType::I64)` |
| `a.copy()` | `a.copy(Order::C)` |
| `a.tolist()` | `a.to_vec::<T>()` |

### Shapes

| NumPy | numers |
| --- | --- |
| `a.reshape(3, 4)` | `a.reshape(&[3, 4])` (a view, `None` if it needs a copy) or `shape::reshape(&a, &[3, 4], Order::C, None)` |
| `a.reshape(-1, 2)` | `a.reshape_copy(&[-1, 2], Order::C)` |
| `a.T`, `a.transpose(axes)` | `a.t()`, `a.transpose(Some(&axes))` |
| `a.ravel()`, `a.flatten()` | `a.ravel(Order::C)`, `a.flatten(Order::C)` |
| `a.squeeze()`, `np.expand_dims` | `a.squeeze(None)`, `a.expand_dims(&[0])` |
| `np.broadcast_to` | `a.broadcast_to(&shape)` |
| `np.concatenate`, `stack`, `vstack`, `hstack` | `shape::concatenate`, `stack`, `vstack`, `hstack`; `shape::join_with` for `out=`, `dtype=` and `casting=` |
| `np.block` | `shape::block` |
| `np.resize(a, shape)`, `a.resize(shape)` | `manip::resize` (repeats), `manip::resize_in_place` (adds zeros) |
| `a.flat[key]`, `a.flat[key] = v` | `index::flat_get`, `index::flat_set` |
| `np.shares_memory`, `may_share_memory` | `a.shares_memory(&b)`, `a.may_share_memory(&b)` |
| `a.byteswap()` | `manip::byteswap` |
| `np.split`, `array_split` | `shape::split`, `array_split` |
| `np.flip`, `np.roll`, `np.tile`, `np.repeat` | `a.flip(..)`, `a.roll(..)`, `a.tile(..)`, `a.repeat(..)` |

### Math

| NumPy | numers |
| --- | --- |
| `a + b`, `np.add(a, b)` | `&a + &b`, or `ufunc::call(Ufunc::Add, &[Arg::Array(&a), Arg::Array(&b)], None)` |
| `np.sqrt`, `exp`, `log`, `sin`, ... | `Ufunc::Sqrt`, `Exp`, `Log`, `Sin`, ... (all in `Ufunc::ALL`) |
| `np.add(a, b, out=o, where=m)` | `ufunc::call_with(Ufunc::Add, &args, Some(o.writer()?), Some(&m), Casting::SameKind)` |
| `np.where(c, x, y)` | `c.where_select(&x, &y)` |
| `np.clip` | `a.clip(Some(low), Some(high), None)` |
| `np.sum`, `prod`, `mean`, `std`, `var`, `min`, `max` | `reduce::reduce(&a, Reduction::Sum, axes, keepdims, ddof)` |
| `np.argmax`, `argmin`, `any`, `all` | `Reduction::Argmax`, `Argmin`, `Any`, `All` |
| `np.nansum`, `nanmean`, ... | `reduce::nan_reduce(&a, NanOp::Sum, ..)` |
| `np.cumsum`, `cumprod` | `reduce::cumsum`, `cumprod` |
| `np.round`, `isclose`, `allclose` | `math_fn::round`, `isclose`, `allclose` |
| `np.diff`, `gradient`, `interp`, `convolve` | `math_fn::diff`, `gradient`, `interp`, `convolve` |
| `np.histogram`, `bincount` | `math_fn::histogram`, `index::bincount` |
| `np.real`, `imag`, `conj`, `angle` | `complex::real`, `imag`, `conj`, `angle` |

### Sorting and sets

| NumPy | numers |
| --- | --- |
| `np.sort`, `argsort` | `a.sort(Some(-1), SortKind::Quicksort)`, `a.argsort(..)` |
| `np.searchsorted` | `a.searchsorted(&v, SearchSide::Left)` |
| `np.sort(descending=True)`, `argsort(descending=True)` | `sort::sort_descending_in_place`, `sort::argsort_descending` |
| `np.median`, `percentile`, `quantile` | `a.median(..)`, `a.percentile(..)`, `a.quantile(..)`; `sort::quantile_with` for weights, several axes and `nanquantile` |
| `np.unique` | `sort::unique(..)` |
| `np.nonzero`, `count_nonzero` | `a.nonzero()`, `a.count_nonzero()` |
| `np.isin`, `intersect1d`, `union1d` | `math_fn::isin`, `intersect1d`, `union1d` |

### Submodules

| NumPy | numers |
| --- | --- |
| `a @ b`, `np.dot`, `np.einsum` | `linalg::matmul`, `dot`, `einsum` |
| `np.linalg.solve`, `inv`, `det` | `linalg::solve`, `inv`, `det` |
| `np.linalg.eig`, `eigh`, `svd`, `qr`, `cholesky` | `linalg::eig`, `eigh`, `svd`, `qr`, `cholesky` |
| `np.linalg.lstsq`, `pinv`, `norm` | `linalg::lstsq`, `pinv`, `norm` |
| `np.fft.fft`, `ifft`, `rfft`, `irfft` | `fft::fft(&a, n, axis, Norm::Backward)`, ... |
| `np.fft.fftn`, `fftfreq`, `fftshift` | `fft::fftn`, `fftfreq`, `fftshift` |
| `np.random.default_rng(42)` | `Generator::from_u64(42)` |
| `rng.random`, `normal`, `integers`, `choice` | `rng.random`, `rng.normal`, `rng.integers`, `rng.choice` |
| `np.random.PCG64`, `MT19937`, `SeedSequence` | `Pcg64`, `random::Mt19937`, `SeedSequence` |
| `np.random.seed(42)`; `np.random.randn(3)` | `let mut rs = RandomState::new(42)`; `rs.standard_normal(Some(&[3]))` |
| `np.polyfit`, `polyval`, `roots` | `poly::polyfit`, `polyval`, `roots` |
| `np.polynomial.chebyshev.chebval` | `poly::val(Basis::Chebyshev, ..)` |
| `np.testing.assert_allclose` | `testing::assert_allclose` |

### Strings, dates, records and masks

| NumPy | numers |
| --- | --- |
| `np.strings.upper`, `lower`, `title`, ... | `string_ops::recase(&a, Case::Upper)`, ... |
| `np.strings.find`, `count`, `startswith`, ... | `string_ops::find(&a, &sub, &start, &end, Find::..)` |
| `np.strings.strip`, `replace`, `zfill`, `partition` | `string_ops::strip`, `replace`, `zfill`, `partition` |
| `a.astype("M8[s]")`, `d + t`, `d - e` | `a.astype(DType::Datetime(TimeUnit::parse("s")?))`, `ufunc::call(Ufunc::Add, ..)`, ... |
| `np.isnat`, `np.datetime_as_string` | `datetime::isnat`, `datetime::datetime_as_string` |
| `np.busday_count`, `busday_offset`, `is_busday` | `busday::busday_count`, `busday_offset`, `is_busday` with a `busday::BusdayCalendar` |
| `a["x"]`, `a["x"] = v` | `structured::field(&a, "x")`, `structured::set_field(&a, "x", &v)` |
| `np.ma.masked_array(a, mask=m)` | `ma::MaskedArray::new(a, Some(m))` |

### Files

| NumPy | numers |
| --- | --- |
| `np.save`, `np.load` (`.npy`) | `write_npy`, `read_npy` |
| `np.savez`, `savez_compressed`, `np.load` (`.npz`) | `io_npz::savez`, `savez_compressed`, `load_npz` |
| `np.savetxt`, `loadtxt`, `genfromtxt` | `io_text::savetxt`, `loadtxt`, `genfromtxt` |
| `np.frombuffer`, `fromfile`, `a.tofile` | `io_binary::frombuffer`, `fromfile`, `tofile` |

### Printing and state

| NumPy | numers |
| --- | --- |
| `str(a)`, `repr(a)` | `array_str(&a, &get_printoptions())`, `array_repr(..)` |
| `np.set_printoptions`, `np.printoptions` | `set_printoptions`, `with_printoptions` |
| `np.errstate`, `seterr`, `geterr` | `with_errstate`, `set_err`, `get_err` |

What is not there yet, and where numers differs from NumPy on purpose, is in
[COMPATIBILITY.md](../COMPATIBILITY.md).
