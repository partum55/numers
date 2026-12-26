---
name: release
description: Release a new version of numers to PyPI, crates.io and GitHub. Use when the owner asks to release, publish, tag or bump the version.
---

A pushed `v*` tag publishes for good. Merging into `main` and tagging each need the owner's yes for this version; a yes
for an earlier release does not carry over.

1. On `dev`, one commit `release: X.Y.Z` that changes:
   - `Cargo.toml` (`workspace.package.version`), then `Cargo.lock` through `cargo update --workspace`
   - `crates/numers-pyo3/Cargo.toml` (the version of the `numers` dependency)
   - `pyproject.toml` (a pre-release is `1.0.0-rc.1` in Cargo and `1.0.0rc1` here)
   - `CHANGELOG.md`: move `Unreleased` under `## [X.Y.Z] - date`. That section becomes the GitHub release notes.
2. Run `cargo semver-checks -p numers` (`cargo install --locked cargo-semver-checks` if it is missing) and tell the owner about any break in the Rust API that the version does not show.
3. Open a PR from `dev` to `main` and wait for all of its CI. Windows and macOS finish last.
4. After the yes, merge it, then tag the merge commit on `main` and push the tag. `release.yml` builds nothing: it waits
   for the CI run on `main` of exactly that commit and publishes its files, so a tag on any other commit fails.
   The `pypi` and `crates-io` environments then wait for the owner's approval in the Actions run. Leave that to them.
5. Check that the version is on PyPI, on crates.io (`numers` and `numers-pyo3`) and in the GitHub releases, and report
   each one. A rerun skips crates that are already published.
