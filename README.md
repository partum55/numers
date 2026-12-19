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

- **The NumPy API.** For numeric code, change the import and keep the rest: broadcasting, type promotion, `out=`, `where=`,
  `errstate`, `linalg`, `fft`, `random`, `.npy`, `.npz` and text files.
- **The same results.** Values, dtypes, warnings and errors follow NumPy 2.x, and the same seed gives the same
  random numbers. [COMPATIBILITY.md](https://github.com/partum55/numers/blob/main/COMPATIBILITY.md) lists the differences.
- **One library, two languages.** `crates/numers` holds every array, dtype and function; the Python module only
  converts arguments and calls it.
- **Tuned to your processor.** On x86-64 the AVX-512, AVX2 or plain loops are picked at start, and arrays from 128K
  elements are split between threads, with results that are the same to the bit.
- **Shares memory with your other libraries.** Arrays move between numers, NumPy, PyTorch and others without
  a copy, through the buffer protocol, `__array_interface__` and DLPack.

## Not supported yet

- Computing with `datetime64`, `timedelta64` and structured dtypes: they can be stored, indexed and moved, but
  ufuncs, sorting and reductions on them raise `NotImplementedError`.
- `numpy.strings`, `numpy.char`, `numpy.ma`, record arrays.
- The object dtype, `StringDType` and non-native byte order are not planned.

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

Arrays from 128K elements are split between threads, one per logical processor. `NUMERS_NUM_THREADS=1` turns that off.

## Benchmarks

Benchmarks for 1.0.0 are being measured and will be published here. Each result is checked against NumPy before
it is timed; the method and all timings will be in
[`bench/results.md`](https://github.com/partum55/numers/blob/main/bench/results.md).

## Roadmap

- **Data types:** computing with dates and structured arrays, more on strings, masked arrays.
- **Speed:** sorting, short arrays, matrix products and decompositions.

## Contributing

Issues and pull requests are welcome: see [CONTRIBUTING.md](https://github.com/partum55/numers/blob/main/CONTRIBUTING.md)
for how to build and test. Report security issues as [SECURITY.md](https://github.com/partum55/numers/blob/main/SECURITY.md) says.

## Acknowledgements

numers is built on [PyO3](https://github.com/PyO3/pyo3) and [faer](https://github.com/sarah-quinones/faer-rs),
and follows the behaviour of [NumPy](https://numpy.org).

## License

[MIT](https://github.com/partum55/numers/blob/main/LICENSE)
