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
  <a href="https://github.com/partum55/numers/actions/workflows/ci.yml"><img src="https://github.com/partum55/numers/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/numers/"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fpypi.org%2Fsimple%2Fnumers%2F%3Fformat%3Dapplication%2Fvnd.pypi.simple.v1%2Bjson&amp;query=%24.versions%5B-1%3A%5D&amp;label=pypi&amp;prefix=v&amp;color=orange" alt="PyPI"></a>
  <a href="https://crates.io/crates/numers"><img src="https://img.shields.io/crates/v/numers" alt="crates.io"></a>
  <img src="https://img.shields.io/badge/python-3.12%E2%80%933.15-3776ab" alt="Python 3.12 to 3.15">
  <img src="https://img.shields.io/badge/numpy-2.x-013243" alt="NumPy 2">
  <img src="https://img.shields.io/badge/rust-1.89%2B-b7410e" alt="Rust 1.89+">
  <img src="https://img.shields.io/badge/status-release%20candidate-blue" alt="Release candidate">
  <a href="https://github.com/partum55/numers/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
</p>

<p align="center">
  <b>Docs</b>: <a href="https://docs.rs/numers">Rust API</a> · <a href="https://github.com/partum55/numers/blob/main/docs/rust-guide.md">Rust guide</a> · <a href="https://numpy.org/doc/stable/reference/">Python (NumPy's API)</a> · <a href="https://github.com/partum55/numers/blob/main/COMPATIBILITY.md">Compatibility</a>
  &nbsp;|&nbsp; <a href="https://github.com/partum55/numers#benchmarks">Benchmarks</a>
  &nbsp;|&nbsp; <a href="https://github.com/partum55/numers/blob/main/CHANGELOG.md">Changelog</a>
  &nbsp;|&nbsp; <a href="https://github.com/partum55/numers/releases/latest">Releases</a>
</p>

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
- **One library, two languages.** Python and Rust call the same core, so they get the same results.
- **Tuned to your processor.** On x86-64 the AVX-512 or AVX2 loops are picked at start, and large arrays are split between threads.
- **Shares memory with your other libraries.** Arrays move between numers, NumPy, PyTorch and others without
  a copy, through the buffer protocol, `__array_interface__` and DLPack.

## Install

1.0.0 is a release candidate, so ask for it by name.

**Python**

```bash
pip install --pre numers
```

**Python** (uv)

```bash
uv add --prerelease allow numers
```

**Rust**

```bash
cargo add numers@1.0.0-rc.4
```

Wheels are built for Linux (x86_64, aarch64), Windows (x64) and macOS (Intel, Apple silicon). Elsewhere
pip builds from source, which needs Rust 1.89+.

## Benchmarks

Each bar is NumPy's median time divided by numers' on the same array, and each result is checked against NumPy
before it is timed. The charts show the 22 most used operations, picked by how common they are, not by the result.
Measured on the `v2/rc4-speed` branch at commit `17ab4fe` (version string 1.0.0rc3, before the 1.0.0-rc.4 release),
built with plain `maturin develop --release`, against NumPy 2.5.5 with its OpenBLAS, in a cloud container (KVM virtual
machine, 4 cores of an Intel Xeon at 2.3 GHz with AVX-512, 16 GiB RAM, Linux, Python 3.13), not on a quiet desktop.
Three full runs gave geometric-mean speedups of 0.920, 0.931 and 0.924 over all 3,198 timings; the median run is kept.
For 1.0.0-rc.2 they were 0.644, 0.637 and 0.634. The release also vectorizes the loops of `log`, `sqrt`, `a + b` and some
others again, which these runs do not have yet.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/bench-ops-dark.svg">
  <img src="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/bench-ops-light.svg" alt="Speedup of numers over NumPy for the 22 most used operations on 1,000,000 float64 elements and 1000 by 1000 matrices: 4.8 times faster for a boolean mask, 0.08 times for unique; 15 faster, 7 slower">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/bench-sizes-dark.svg">
  <img src="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/bench-sizes-light.svg" alt="Speedup of numers over NumPy from 100 to 10 million elements for a + b, sum, sort and exp">
</picture>

numers is faster on 1,336 of the 3,198 timings. Where it is slower:

- **Sorting:** `sort`, `argsort` and `unique` run at 0.1x to 0.3x from 10,000 elements on. NumPy sorts with
  AVX-512 kernels; numers' sorts are plain Rust.
- **Small arrays:** under about 10,000 elements most functions run at 0.4x to 0.9x, because the fixed cost of a call
  from Python is higher than NumPy's. The geometric mean is 1.05x at 100 elements (scalars and small creations), 0.80x
  at 10,000 and 0.94x at 1,000,000.
- **Transcendental functions below 1M elements:** `exp`, `log`, `tan` and the like run at 0.2x to 0.5x there, where
  NumPy uses Intel's vectorized math library; from 1M elements numers' threads make most of them faster.
- **Matrices:** `a @ b`, `solve`, `inv` and `svd` of 1000 by 1000 matrices run at 0.35x to 0.6x (faer against
  OpenBLAS), and the 1-D `dot` and `norm` at about 0.2x of OpenBLAS's threaded kernels at 1M elements.
- **`empty`:** numers zeroes new memory on purpose, so `np.empty` of 100,000 to 1,000,000 elements is 0.01x to 0.02x.

Three results differ from NumPy and are not timed: `frompyfunc` (numers has no object dtype), `lstsq` (its rank is int64,
NumPy's int32) and the legacy `multivariate_normal` (another SVD sign). All 550 timed cases are in
[`bench/results.md`](https://github.com/partum55/numers/blob/main/bench/results.md). To measure on your machine,
see [Development](#development).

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

## Platforms

| Platform | Python |
|---|---|
| Linux x86_64, aarch64 | wheel |
| macOS Intel, Apple silicon | wheel |
| Windows x64 | wheel |
| Anything else | builds from source, needs Rust 1.89+ |

## How it works

<details>
<summary><b>One core, two languages</b>: the Rust crate does the work</summary>

`crates/numers` holds every array, dtype and function. `crates/numers-py` only converts Python
arguments and calls the core, so Rust and Python get the same results.
</details>

<details>
<summary><b>One build, every processor</b>: AVX-512, AVX2 and plain x86-64</summary>

The loops are compiled for AVX-512, AVX2 and plain x86-64, and the best one is picked when numers starts.
</details>

<details>
<summary><b>Threads</b>: from 128K elements, one per logical processor</summary>

Arrays from 128K elements are split between threads, one per logical processor; `NUMERS_NUM_THREADS=1` turns that
off. Either way the results are the same, to the bit.
</details>

## Development

**Environment**

```bash
uv venv
```

**Activate it**

```bash
source .venv/bin/activate
```

**Build tools**

```bash
uv pip install maturin numpy pytest hypothesis
```

**Build numers into the environment**

```bash
maturin develop --release
```

**Rust format**

```bash
cargo fmt --check
```

**Rust lints**

```bash
cargo clippy --workspace --all-targets -- -D warnings
```

**Rust tests**

```bash
cargo test -p numers --release
```

**Python tests**

```bash
python -m pytest -q tests
```

**Benchmarks** (writes `bench/results.json`; add `--one-thread` to pin NumPy's BLAS)

```bash
python bench/readme.py
```

**Charts** (redraws `docs/assets/bench-*.svg` and `bench/results.md`)

```bash
python bench/charts.py
```

## Roadmap

- **1.0:** benchmarks, and the differences NumPy's own test suite still finds.
- **1.1:** strings, dates, `object` and structured arrays, masked arrays.
- **Speed:** a faster `sort`, faster `exp`, `log` and `sin` on small arrays, threads for more reductions.

## License

[MIT](LICENSE)
