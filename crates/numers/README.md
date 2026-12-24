<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/logo-dark.svg">
    <img src="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/logo-light.svg" alt="numers" width="420">
  </picture>
</p>

<p align="center">
  <b>NumPy for Rust, in pure Rust.</b><br>
  N-dimensional arrays, ufuncs, linear algebra, FFT and random numbers, with NumPy's rules and results.
</p>

<p align="center">
  <a href="https://github.com/partum55/numers/actions/workflows/ci.yml"><img src="https://github.com/partum55/numers/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://crates.io/crates/numers"><img src="https://img.shields.io/crates/v/numers" alt="crates.io"></a>
  <img src="https://img.shields.io/badge/rust-1.89%2B-b7410e" alt="Rust 1.89+">
  <a href="https://docs.rs/numers"><img src="https://img.shields.io/docsrs/numers" alt="docs.rs"></a>
  <a href="https://github.com/partum55/numers/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
</p>

<p align="center">
  <b>Docs</b>: <a href="https://docs.rs/numers">API</a> · <a href="https://github.com/partum55/numers/blob/main/docs/rust-guide.md">Rust guide</a> · <a href="https://github.com/partum55/numers/tree/main/crates/numers/examples">Examples</a> · <a href="https://github.com/partum55/numers/blob/main/COMPATIBILITY.md">Compatibility</a>
</p>

```rust
use numers::linalg::solve;
use numers::{Array, DType, Generator};

// 3x + y = 9, x + 2y = 8
let a = Array::from_vec(vec![3.0, 1.0, 1.0, 2.0], &[2, 2])?;
let b = Array::from_vec(vec![9.0, 8.0], &[2])?;
assert_eq!(solve(&a, &b)?.to_vec::<f64>(), Some(vec![2.0, 3.0]));

// the same numbers as np.random.default_rng(42).random(3)
let mut rng = Generator::from_u64(42);
let x = rng.random(&[3], DType::F64)?;
assert_eq!(x.to_vec::<f64>().unwrap()[0], 0.7739560485559633);
```

- **One array type.** `Array` holds any dtype and any number of dimensions (up to 64), with byte
  strides and views that share memory, like `numpy.ndarray`.
- **NumPy's rules.** Type promotion (NEP 50), broadcasting, `out=`, `where=`, `errstate`,
  rounding and error messages follow NumPy 2.x. `Generator` draws the same numbers as NumPy for
  the same seed. The differences are listed in
  [COMPATIBILITY.md](https://github.com/partum55/numers/blob/main/COMPATIBILITY.md).
- **More than numbers.** Strings with the functions of `numpy.strings` (`string_ops`), dates and times with
  business days (`datetime`, `busday`), fields of structured arrays (`structured`) and masked arrays (`ma`).
- **Pure Rust.** The same crate is the core of the [numers](https://pypi.org/project/numers/) Python package.
- Rust 1.89 or newer. Large loops run on threads; `NUMERS_NUM_THREADS=1` turns that off.

## Install

**Rust**

```bash
cargo add numers
```

## Usage

The [Rust guide](https://github.com/partum55/numers/blob/main/docs/rust-guide.md) covers the
array model, errors, floating-point error state, threads and a NumPy to numers table. Each
example runs as it is:

**Run an example**

```bash
cargo run -p numers --release --example linalg
```

The examples are `arrays`, `views`, `ufuncs`, `linalg`, `fft`, `random`, `io` and `float16`.

## License

[MIT](https://github.com/partum55/numers/blob/main/LICENSE). Parts follow NumPy and other libraries, whose notices are in
[THIRD_PARTY.md](https://github.com/partum55/numers/blob/main/THIRD_PARTY.md).
