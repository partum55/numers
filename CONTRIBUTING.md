# Contributing

Thanks for taking the time. Issues and pull requests are welcome.

## Before you start

- For a bug, open an issue with the steps to reproduce it.
- For a feature, open an issue first, so we agree on it before you write code.

## Making a change

1. Fork, then create a branch from `dev`: `git switch -c fix/short-name origin/dev`.
2. Set up and run the checks as [Development](#development) says. They must pass.
3. Commit in [Conventional Commits](https://www.conventionalcommits.org) style: `fix: handle empty input`.
4. Open a pull request against `dev` and fill in the template.

Keep a pull request to one change. Add a test for a fix, and a line to `CHANGELOG.md` under `Unreleased`.
A change to the public API also needs `python tools/gen_stubs.py` (after `maturin develop`, with NumPy installed),
which rewrites the `.pyi` stubs; `tests/test_stubs.py` fails until it is run.

## Development

Building needs Rust 1.89+ and [uv](https://docs.astral.sh/uv/).

```bash
uv venv && source .venv/bin/activate
uv pip install maturin numpy pytest hypothesis
maturin develop --release                              # build numers into the environment
```

The checks CI runs:

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p numers --release
python -m pytest -q tests
```

Benchmarks against NumPy:

```bash
python bench/readme.py    # writes bench/results.json; add --one-thread to pin NumPy's BLAS
python bench/charts.py    # redraws docs/assets/bench-*.svg and bench/results.md
```
