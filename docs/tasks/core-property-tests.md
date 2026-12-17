# Task: property tests for the trusted core of numers v2

All `unsafe` in numers lives in a small trusted core:
- `array.rs`: bounds-checked views on a shared `Storage`;
- `layout.rs`;
- `kernels/walk.rs`, `kernels/par.rs` and `kernels/ufunc_loops.rs`.

This core is covered by example-based unit tests and a miri run. Add property tests that try to break its invariants with random shapes, strides and offsets.

## Scope (only these files)
- `crates/numers/tests/props_*.rs` (new).
- `crates/numers/Cargo.toml`: add `proptest` as a dev-dependency.
- If a test finds a real bug, do not fix it in the same PR. Mark the test `#[ignore = "bug: ..."]` and describe the bug with a minimal repro in the PR description. The maintainer decides where the fix goes.

## Properties to cover (public API only)
1. **`Array::new` and `Array::view`.** Random shape, strides (including negative and zero) and offset. Either the result is an error, or every reachable element lies inside the storage: check with `get_scalar` at the corner indices. It must never panic.
2. **`slice`, `permute`, `t`, `reshape`, `broadcast_to`, `view_as`.** Element `(i…)` of the view equals the element of the base that the NumPy formula gives. Compare against a reference computed by hand from a flat `Vec`.
3. **`copy(Order)` and `to_vec`** keep values and C-order element order for any strided view, including non-contiguous and negative-stride views.
4. **Elementwise ops.** `map_unary`, `map_binary` and `map_ternary`, plus the `_into` variants, on random broadcastable shapes and views. Results equal a scalar reference loop. When `out` overlaps an input, the result is as if inputs were copied first (NumPy semantics).
5. **`ufunc::call`** for `add`, `multiply`, `maximum` and `less` on random dtypes and shapes. It equals an elementwise loop over `Scalar` values with `result_type` promotion.
6. **`zip_lanes_into` and `for_each_row(_mut)`** on random axes and strided inputs: every lane is visited exactly once.
7. **`index::get` and `set`** with random int, slice, newaxis and ellipsis keys. Results agree with composing `slice` and `view`, and `get` after `set` reads back the value.

Keep the case counts moderate: the whole suite must finish in under 60 s in `--release`. Also run the props on small sizes under miri and report the result in the PR:
`cargo +nightly miri test -p numers --test props_views -- --test-threads=1` (use `PROPTEST_CASES=8`).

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
