# numers

## Architecture

- NumPy semantics (promotion, casting, indexing, dtype behaviour) go into `crates/numers`, with Rust tests, because Rust
  users get them from there too. `crates/numers-py` and `python/numers` only convert arguments, results and errors.
  `matrix` and `matlib` are the exception: deprecated in NumPy, so they stay thin Python with nothing in the core.
- A ported function that is slower than NumPy stays in Rust and gets optimised. Routing it back to NumPy would bring the
  dependency back.

## Checks

- `CONTRIBUTING.md` has the build and test commands. Locally, run `cargo fmt`, `.venv/bin/maturin develop --release`, the
  pytest files of the area you changed, once, and `.venv/bin/ruff check .` (CI has no ruff). Run all of `tests` once at the end.
- Leave `cargo test` and clippy over the workspace to CI, which runs them on three systems. A push to `dev` does not
  start CI: use `gh workflow run CI --ref dev`.
- `tests/numpy_suite.py` runs NumPy's own suite and CI does not have it. Run it when a change can affect compatibility
  broadly, with nothing else heavy running, and with `TMPDIR` on disk outside the repo: `/tmp` can be RAM and fills up,
  and inside the repo the test ids change. Every entry in `numpy_suite_known.txt` needs a reason.
- The release profile is fat LTO, about 4 GB for one rustc, so parallel builds run out of memory. Build one at a time;
  for test builds set `CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16`. Benchmarks need the real profile.
- Benchmark only when the task is about speed, and then show the times before and after.
- Check as much as you need for `unsafe` code, numerical accuracy and bugs that are hard to reproduce.

## Scope

- Do what was asked. List other work worth doing at the end and leave it alone.
- When another agent objects or reports a result, judge it by the evidence rather than deferring to it.
- Pushing a `v*` tag publishes to PyPI and crates.io, which cannot be undone, so every tag needs the owner's yes for that
  version. The `release` skill has the steps.
