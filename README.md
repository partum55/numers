<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/logo-dark.svg">
    <img src="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/logo-light.svg" alt="numers" width="420">
  </picture>
</p>

<p align="center">
  <b>NumPy 2.x, rewritten in Rust, for Rust and Python.</b><br>
  One array type of its own, <code>numers.Array</code>. No NumPy at run time.
</p>

<p align="center">
  <a href="https://github.com/partum55/numers/actions/workflows/ci.yml"><img src="https://github.com/partum55/numers/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/numers/"><img src="https://img.shields.io/pypi/v/numers" alt="PyPI"></a>
  <a href="https://crates.io/crates/numers"><img src="https://img.shields.io/crates/v/numers" alt="crates.io"></a>
  <img src="https://img.shields.io/badge/python-3.12%E2%80%933.15-3776ab" alt="Python 3.12 to 3.15">
  <img src="https://img.shields.io/badge/numpy-2.x-013243" alt="NumPy 2">
  <img src="https://img.shields.io/badge/rust-1.89%2B-b7410e" alt="Rust 1.89+">
  <img src="https://img.shields.io/badge/status-alpha-orange" alt="Early alpha">
  <a href="https://github.com/partum55/numers/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
</p>

<p align="center">
  <b>Docs</b>: <a href="https://docs.rs/numers">Rust API</a> · <a href="https://github.com/partum55/numers/blob/main/docs/rust-guide.md">Rust guide</a> · <a href="https://numpy.org/doc/stable/reference/">Python (NumPy's API)</a> · <a href="https://github.com/partum55/numers/blob/main/COMPATIBILITY.md">Compatibility</a>
  &nbsp;|&nbsp; <a href="https://github.com/partum55/numers/blob/main/bench/results.md">Benchmarks</a>
  &nbsp;|&nbsp; <a href="https://github.com/partum55/numers/blob/main/CHANGELOG.md">Changelog</a>
  &nbsp;|&nbsp; <a href="https://github.com/partum55/numers/releases/latest">Releases</a>
</p>

```python
import numers as np

a = np.arange(6.0).reshape(2, 3)
b = np.arange(3.0)
c = a * 2 + b   # shapes broadcast as in NumPy
c.sum()         # 36.0
```

- **A NumPy replacement, not a wrapper.** The core is the Rust crate `numers`: arrays, dtypes,
  NEP 50 promotion, ufuncs with `out=`, `where=` and `errstate`, reductions, indexing, sorting,
  `linalg`, `fft`, `random`, `.npy`, `.npz` and text files. Results, warnings and errors follow
  NumPy 2.x; the differences are listed in [COMPATIBILITY.md](https://github.com/partum55/numers/blob/main/COMPATIBILITY.md).
- **For Rust,** the crate works on its own, with no Python and no NumPy. Start with the
  [Rust guide](https://github.com/partum55/numers/blob/main/docs/rust-guide.md) and the
  [examples](https://github.com/partum55/numers/tree/main/crates/numers/examples).
- **For Python,** `import numers as np` gives you `numers.Array`, which does not import NumPy.
  What is not ported to Python yet raises `AttributeError`; nothing falls back to NumPy.
- **Works with NumPy and the rest.** `np.asarray` takes NumPy arrays and anything with the buffer
  protocol or `__array_interface__` without copying, and numers arrays go the other way through
  the same protocols and DLPack.
- Python 3.12 to 3.15, one wheel for all of them.

## Install

**Python**

```bash
pip install numers
```

**Python** (uv)

```bash
uv add numers
```

**Rust**

```bash
cargo add numers
```

Wheels are built for Linux (x86_64, aarch64), Windows (x64) and macOS (Intel, Apple silicon). Elsewhere
pip builds from source, which needs Rust 1.89+.

## Benchmarks

These numbers are from release 0.1.5. Measured, not estimated: every bar is NumPy's median time divided by numers' on the same array,
with each result checked against NumPy before it is timed.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/bench-ops-dark.svg">
  <img src="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/bench-ops-light.svg" alt="Speedup of numers over NumPy for 20 operations on 1,000,000 float64 elements: up to 5.9 times faster for where, 0.41 times for sort">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/bench-sizes-dark.svg">
  <img src="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/bench-sizes-light.svg" alt="Speedup of numers over NumPy from 100 to 10 million elements for std, cumsum, add and sort">
</picture>

- **Faster:** `where`, boolean masks, `cumsum`, `median`, `std` and `histogram`, reductions on
  small arrays, where numers spends less time per call before the loop starts, and elementwise math
  from 128K elements, where numers splits the work between threads: at 1M elements `a + b` is 2.2×,
  `exp` 1.34× and `log` 1.86×.
- **Slower, and the current work:** `exp`, `log` and `tanh` below 128K elements, where numers runs
  them on one thread and NumPy's loops are faster per core (0.5× to 0.6×), and `sort` and `unique`
  (about 0.4×, a radix sort is planned). numers puts a matrix product on threads only from
  1024×1024, while NumPy's `a @ b` uses every core through OpenBLAS: at 512×512 that is 0.43×, and
  1.09× with NumPy on one thread too.

All numbers, including the matrix functions, are in [`bench/results.md`](https://github.com/partum55/numers/blob/main/bench/results.md).
They come from a 4-thread Intel Xeon at 2.3 GHz with AVX-512 in a cloud VM, so yours will differ. To measure
on your machine and redraw the charts, see [Development](#development).

## Usage

### Python

numers has NumPy's API: import it where you imported NumPy, as in the example at the top. The
Python layer is being rebuilt on the v2 core, so for now it covers less than the Rust crate.

### Rust

The crate `numers` is the same library without Python or NumPy:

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

## Status

Early alpha. Next up is speed where numers is still behind: faster `power`, `sin` and the
other transcendental functions, threads for more reductions, and a radix sort.

## License

[MIT](LICENSE)
