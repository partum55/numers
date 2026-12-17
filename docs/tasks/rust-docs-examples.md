# Task: Rust user docs and examples for numers v2

numers is a NumPy 2.x replacement usable directly from Rust. The Rust side has no user guide yet, and the README still describes the old NumPy-backed 0.1 design.

## Scope (only these files)
1. `crates/numers/examples/*.rs`: 6–8 small, runnable examples using only the public API (`numers::*`):
   - creating arrays and dtypes;
   - views, slicing and broadcasting;
   - ufuncs and reductions with `ErrState`;
   - linear algebra;
   - FFT;
   - random (`Generator`, `Pcg64`);
   - `.npy`/`.npz`/text I/O;
   - float16.

   Each one must run with `cargo run -p numers --example <name>`.
2. `docs/rust-guide.md`: a concise guide built from those examples. It covers:
   - the core model: one dynamic `Array`, `DType`, `Scalar`, byte strides, shared `Storage` and views;
   - errors;
   - floating-point error state;
   - threading;
   - the mapping from NumPy names to numers calls, as a table of common functions.
3. `crates/numers/README.md` (the crates.io page; set `readme` in `crates/numers/Cargo.toml`): a short Rust-first intro plus one example.
4. Root `README.md`: rewrite the intro for v2.
   - numers is a NumPy 2.x replacement in Rust, for both Rust and Python.
   - It has its own `numers.Array` and needs no NumPy at runtime.
   - It interoperates with NumPy via the buffer protocol, `__array_interface__` and DLPack.
   - Link to COMPATIBILITY.md and the Rust guide.
   - Keep the badges and logo. Drop the claims about falling back to NumPy.

If an example shows that a public API is awkward or missing, do not change `src/`. List it in the PR description as a finding.

## Rules for every task
- Base branch: `v2/clean-core`. Make a feature branch, open a PR into `v2/clean-core` (not `main`).
- Code, comments and commits in English (Conventional Commits). Minimal code, no speculative abstractions, no benchmarks.
- Architecture: all logic lives in `crates/numers` (a first-class Rust library); `crates/numers-py` is only the road to Python. `unsafe` only in the trusted core (`array.rs`, `storage.rs`, `scalar.rs`, `kernels/*`) and `numers-py/src/ffi.rs`.
- Other work runs in parallel (Phase C edits `crates/numers-py`, `python/`, `tests/test_*.py` and parts of core). Stay inside the files your task names so the PR merges cleanly.
- Gates before the PR:
  ```sh
  E="CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_BUILD_JOBS=4"
  cargo fmt --all --check
  env $E cargo clippy --workspace --all-targets -- -D warnings
  env $E cargo test -p numers --release
  ```

Also run every example in CI order: `for e in crates/numers/examples/*.rs; do cargo run -q -p numers --release --example $(basename $e .rs); done`.
