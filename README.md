<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/logo-dark.svg">
    <img src="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/logo-light.svg" alt="numers" width="420">
  </picture>
</p>

<p align="center">
  <b>NumPy for Python and Rust, written in Rust.</b><br>
  Arrays, ufuncs, linear algebra, FFT and random numbers behind the NumPy API you know.
</p>

<p align="center">
  <a href="https://pypi.org/project/numers/"><img src="https://img.shields.io/pypi/v/numers?label=pypi" alt="PyPI"></a>
  <a href="https://crates.io/crates/numers"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fcrates.io%2Fapi%2Fv1%2Fcrates%2Fnumers&amp;query=%24.crate.max_stable_version&amp;label=crates.io&amp;prefix=v" alt="crates.io"></a>
  <a href="https://pypi.org/project/numers/"><img src="https://img.shields.io/badge/python-3.12%2B-3776ab" alt="Python 3.12+"></a>
  <a href="https://crates.io/crates/numers"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fcrates.io%2Fapi%2Fv1%2Fcrates%2Fnumers%2Fversions&amp;query=%24.versions%5B0%5D.rust_version&amp;label=rust&amp;suffix=%2B&amp;color=b7410e" alt="Rust 1.89+"></a>
  <a href="https://docs.rs/numers"><img src="https://img.shields.io/docsrs/numers" alt="docs.rs"></a>
  <a href="https://github.com/partum55/numers/actions/workflows/ci.yml"><img src="https://github.com/partum55/numers/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/partum55/numers/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/numers" alt="License"></a>
</p>

<p align="center">
  <b>Docs</b>: <a href="https://docs.rs/numers">Rust API</a> · <a href="https://github.com/partum55/numers/blob/main/docs/rust-guide.md">Rust guide</a> · <a href="https://numpy.org/doc/stable/reference/">Python (NumPy's API)</a> · <a href="https://github.com/partum55/numers/blob/main/COMPATIBILITY.md">Compatibility</a>
  &nbsp;|&nbsp; <a href="https://github.com/partum55/numers/blob/main/CHANGELOG.md">Changelog</a>
  &nbsp;|&nbsp; <a href="https://github.com/partum55/numers/releases/latest">Releases</a>
</p>

numers is a reimplementation of NumPy 2.x in Rust. In Python it is a drop-in for numeric NumPy code. In Rust it
gives you NumPy's arrays and semantics (broadcasting, type promotion, the same random streams) with the same
results as the Python side, because both call one core.

## Install

**Python**

```bash
pip install numers
```

```bash
uv add numers
```

NumPy is not needed to compute. To pass arrays to and from NumPy, install it too: `pip install "numers[numpy]"`.

**Rust**

```bash
cargo add numers
```

Wheels are built for Linux (x86_64, aarch64), Windows (x64) and macOS (Intel, Apple silicon), one per platform for
Python 3.12 and later. Elsewhere pip builds from source, which needs Rust 1.89+.

## Quick start

```python
import numers as np

a = np.arange(6.0).reshape(2, 3)
b = np.arange(3.0)
c = a * 2 + b                  # broadcasting
c.sum()                        # 36.0
np.linalg.norm(c, axis=1)      # linear algebra
np.random.default_rng(42).normal(size=3)
```

- **The NumPy API.** Change the import and keep the rest: broadcasting, type promotion, `out=`, `where=`, `errstate`,
  `linalg`, `fft`, `random`, `strings`, `ma`, dates and times, records, `.npy`, `.npz` and text files.
- **The same results.** Values, dtypes, warnings and errors follow NumPy 2.x, and the same seed gives the same
  random numbers. [COMPATIBILITY.md](https://github.com/partum55/numers/blob/main/COMPATIBILITY.md) lists the differences.
- **One library, two languages.** `crates/numers` holds every array, dtype and function; the Python module only
  converts arguments and calls it.
- **Tuned to your processor.** On x86-64 the AVX-512, AVX2 or plain loops are picked at start, and large arrays
  are split between threads, with results that are the same to the bit.
- **Shares memory with your other libraries.** Arrays move between numers, NumPy, PyTorch and others without
  a copy, through the buffer protocol, `__array_interface__` and DLPack.

## Not supported yet

- For dates and times: `diff`, `clip`, `histogram`, `median`, `percentile` and the `nan*` functions, and time zones
  in date strings.
- Structured masked arrays, and `numpy.char.split`, `rsplit` and `splitlines`, which need object arrays.
- `longdouble` is `float64`.
- The object dtype is not planned.

The full list is in [COMPATIBILITY.md](https://github.com/partum55/numers/blob/main/COMPATIBILITY.md#not-yet-implemented).

## Usage

### Python

Import numers where you imported NumPy. Arrays go both ways without a copy:

```python
import numpy
import numers as np

x = np.asarray(numpy.ones((2, 3)))   # NumPy to numers
y = numpy.asarray(x)                 # and back
numpy.zeros(3, dtype=np.float32)     # numers dtypes work in NumPy
```

numers has no Python docs of its own: use [NumPy's reference](https://numpy.org/doc/stable/reference/) and
[COMPATIBILITY.md](https://github.com/partum55/numers/blob/main/COMPATIBILITY.md) for the differences.

### Rust

The crate `numers` is the same library as a Rust API:

```rust
use numers::Array;
use numers::ufunc::{Arg, Ufunc, call};

let a = Array::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
let b = Array::from_vec(vec![10.0, 20.0, 30.0], &[3])?;
let twice = call(Ufunc::Multiply, &[Arg::Array(&a), Arg::Float(2.0)], None)?.array;
let c = call(Ufunc::Add, &[Arg::Array(&twice), Arg::Array(&b)], None)?.array; // shapes broadcast as in NumPy
assert_eq!(c.to_vec::<f64>(), Some(vec![12.0, 24.0, 36.0, 18.0, 30.0, 42.0]));
```

The [Rust guide](https://github.com/partum55/numers/blob/main/docs/rust-guide.md) explains the
array model, errors, floating-point error state and threads, and maps NumPy names to numers.

### Threads

Large arrays are split between threads, one per logical processor: from 128K elements for most functions, sooner
for slow ones (32K for ufuncs that call the C library, 64K for sorting). `NUMERS_NUM_THREADS=1` turns that off.
Matrix products, decompositions and `a[indices]` take one thread per physical core, unless `NUMERS_NUM_THREADS` says
how many.

## Benchmarks

Each bar is NumPy's median time divided by numers' on the same array, so above 1x numers is faster. Each result is
checked against NumPy before it is timed. The bar chart shows 22 of the most used operations, chosen before timing,
not by the result.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/bench-ops-dark.svg">
  <img src="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/bench-ops-light.svg" alt="Speedup of numers over NumPy for 22 common operations on 1,000,000 float64 elements and 1000 by 1000 matrices: from 6 times faster for a[a > 0.5] to 0.39 times for a matrix product; 16 faster, 6 slower">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/bench-sizes-dark.svg">
  <img src="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/bench-sizes-light.svg" alt="Speedup of numers over NumPy from 100 to 10 million elements for a + b, sum, sort and exp">
</picture>

Measured on commit `addc96e`, the code of 2.0.0 except for later changes to how the loop and sort drivers are compiled,
built with plain `maturin develop --release`, against NumPy 2.5.5 with its OpenBLAS. The machine is a cloud virtual
machine, not a quiet desktop: 4 logical cores of an Intel Xeon at 2.8 GHz with AVX-512, 16 GiB RAM, Ubuntu 24.04,
Python 3.13. The benchmark covers the functions, methods, operators and ufuncs that numers 1.1.0 shares with NumPy, and
the most used functions of `numpy.strings`, dates and times and `numpy.ma` (583 cases, 3,389 timings from 100 to 10
million elements); what 2.0.0 adds, such as `matrix`, `memmap`, `nditer` and `float128`, is not timed yet. Three full
runs gave geometric-mean speedups of 1.157, 1.128 and 1.143; the median run is kept.

numers is faster on 1,675 of the 3,389 timings. By size, the geometric mean is 1.15x at 100 elements, 0.99x at
10,000, 1.28x at 1,000,000 and 1.49x at 10 million. One run of 1.1.0 on the same machine gave 1.10x (the 1.08x
published for 1.1.0 came from another processor). Ufuncs gained the most, from 1.00x to 1.28x: at 100,000 elements
`power` went from 0.16x to 1.93x, `arccosh` from 0.20x to 1.66x and `arctan2` from 0.30x to 2.06x. Masked arrays run at
1.34x of `numpy.ma` on average, down from 1.45x. Where numers is slower:

- **Small and medium arrays:** from about 1,000 to 100,000 elements many functions run at 0.4x to 0.9x, because the
  fixed cost of a call from Python is higher than NumPy's and most functions start threads only at 128K elements.
- **Slower than 1.1.0:** `copy` of 100 to 1,000 elements (0.5x, was 1x) and `flip` (0.55x, was 0.87x). `moveaxis`
  went from 3.2x to 1.8x and `rot90` from 6.9x to 3.7x, still faster than NumPy.
- **Transcendental functions at 10,000 elements:** `tan` runs at 0.37x, `arcsin`, `arccosh` and `power` at 0.55x to
  0.7x, `sinh`, `cosh`, `tanh`, `cbrt` and `arctanh` at 0.8x to 0.9x; `exp` and `log` are on par. From 1M elements all
  but `tan` are 1.5x to 3x faster.
- **Float sorting below 1M elements:** `sort` and `unique` of floats run at 0.2x to 0.6x at 1,000 and 10,000
  elements; NumPy sorts with AVX-512 kernels. `argsort` from 1M elements is 2x to 2.8x faster and integer `unique`
  2.8x to 4.6x.
- **Matrices and BLAS:** `a @ b`, `eigh`, `inv` and `solve` of 1000 by 1000 matrices run at 0.39x to 0.48x, `det` at
  0.2x to 0.4x (faer against OpenBLAS); 1-D `dot` and `vecdot` run at 0.4x at 10 million elements.
- **Dates and times:** arithmetic and comparisons of `datetime64` run at 0.2x to 0.5x, `datetime_as_string` at 0.3x
  to 0.45x and `busday_offset` at 0.5x to 0.7x; sorting dates from 10,000 elements is 2x to 3x faster.
- **Strings:** `+` of `str_` arrays and `strings.startswith` run at 0.2x to 0.4x, `strings.strip` at 0.35x; `unique`
  is 1.4x to 2.5x faster and `strings.upper` 2x.
- **Others:** `argpartition` (0.5x from 10,000 elements), `add.at` (0.4x to 0.7x), `cumsum` from 1M elements (0.4x to
  0.45x), `column_stack`, `dstack` and `c_` (0.2x to 0.45x at 1,000 to 100,000 elements), and `broadcast(...).shape`
  (0.39x).
- **`empty`:** numers zeroes new memory on purpose, so `empty` of 100,000 to 1,000,000 elements is 0.01x to 0.04x.

Three results differ from NumPy and are not timed: `frompyfunc` (numers has no object dtype), `lstsq` (its rank is
int64, NumPy's int32) and the legacy `multivariate_normal` (another SVD sign). Every timing is in
[`bench/results.md`](https://github.com/partum55/numers/blob/main/bench/results.md); to measure on your machine, see
[CONTRIBUTING.md](https://github.com/partum55/numers/blob/main/CONTRIBUTING.md#development).

## Roadmap

- **Data types:** the rest of dates and times (`diff`, `median`, `percentile`, time zones), masked results
  of `numers.lib.recfunctions`.
- **Speed:** short arrays, float sorts, date and time arithmetic, transcendental functions below 1M elements, matrix
  products and decompositions.

## Contributing

Issues and pull requests are welcome: see [CONTRIBUTING.md](https://github.com/partum55/numers/blob/main/CONTRIBUTING.md)
for how to build and test. Report security issues as [SECURITY.md](https://github.com/partum55/numers/blob/main/SECURITY.md) says.

## Acknowledgements

numers is built on [PyO3](https://github.com/PyO3/pyo3) and [faer](https://github.com/sarah-quinones/faer-rs),
and follows the behaviour of [NumPy](https://numpy.org).

## License

[MIT](https://github.com/partum55/numers/blob/main/LICENSE). Parts follow NumPy and other libraries, whose notices are in
[THIRD_PARTY.md](https://github.com/partum55/numers/blob/main/THIRD_PARTY.md).
