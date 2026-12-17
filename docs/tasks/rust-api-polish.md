# Task: Rust API polish before 1.0 (findings from PR #34)

The Rust examples in PR #34 exposed friction in the public API of `crates/numers`. Fix it before 1.0, while breaking changes are still free. Start only after Phase C is merged into `v2/clean-core`, since it touches core files.

## Items
1. **`impl Display for Array`**, using `array_str` and the current print options. Also `impl Debug` stays as is or becomes `array_repr`; decide which and document it.
2. **Operator overloads** `std::ops::{Add, Sub, Mul, Div, Rem, Neg, BitAnd, BitOr, BitXor, Not}` for `&Array op &Array` and `&Array op Scalar`/`f64`/`i64`.
   - They go through `ufunc::call` with NEP 50 weak scalars.
   - The output type is `Result<Array>`, since an op can fail; operators cannot return `Result` ergonomically, so choose one of these and document the choice:
     - `Output = Result<Array>`;
     - panic on error with a clear message, with `try_*` methods for the fallible path.
3. **`Reduction::Argmax`/`Argmin` with `axes: None`** on N-d arrays returns the flat index, as `np.argmax(a)` does. This is a NumPy-parity bug; add a test.
4. **`bool: Item`**, so `map_unary::<_, bool>` and `as_slice::<bool>` work. Keep `RawBool` internal if possible.
5. **One error type for I/O.** `write_npy`/`read_npy` return `numers::Error`, the same as the rest. Fold `NpyError` into `Error` variants and keep the io cause message.
6. **`Array::item::<T>()`** for 0-d or size-1 arrays: a typed read that returns `Result<T>` with a cast check.
7. **`Array::reshape` returns `Result<Array>`**: `Error::ShapeMismatch` for a bad size; it copies when a view is impossible, as NumPy does. Keep the view-only variant under a clear name, e.g. `reshape_view -> Option`.
8. **Ergonomic slicing.** Add an `s![..]`-style macro or builder (`a.slice_axes(&[..])`) producing `IndexItem`s, plus `IndexOutput::into_array()`.
9. **`random::default_rng(seed)`** as an alias of `Generator::from_u64`, plus `default_rng_entropy()` (or `Option<u64>`).
10. **Rustdoc.**
    - Fix the 3 broken intra-doc links: `EinsumOptimize`/`EinsumPath` link the private `einsum_path`, and `result_type` is unresolved.
    - Document every public item. Add `#![warn(missing_docs)]` to `lib.rs` and bring `cargo doc` to zero warnings.
    - Review `lib.rs` re-exports: everything public becomes a 1.0 promise, so make anything that is not meant for users `pub(crate)`.

Update `docs/rust-guide.md` and `crates/numers/examples/*` to use the new APIs. Record any user-visible change in CHANGELOG.md under Unreleased.

## Rules
- Base on `v2/clean-core` after the Phase C merge; PR into `v2/clean-core`.
- All logic in core. `numers-py` adapts only where a signature it calls changed.
- Minimal code; no new dependencies.
- Gates:
  - `cargo fmt --all --check`;
  - `cargo clippy --workspace --all-targets -D warnings`;
  - `cargo test -p numers --release`;
  - `cargo doc -p numers --no-deps` with no warnings;
  - all examples run;
  - `maturin develop --release && pytest tests -q`.
