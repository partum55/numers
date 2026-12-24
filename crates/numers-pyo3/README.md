# numers-pyo3

Passes the arrays of the Python package [numers](https://github.com/partum55/numers) to a
[PyO3](https://pyo3.rs) extension module of your own and back, without copying.

```rust,ignore
#[pyfunction]
fn solve<'py>(py: Python<'py>, a: Arg, b: Arg) -> PyResult<Bound<'py, PyAny>> {
    let x = guard(py, "solve", || linalg::solve(&a.0, &b.0))?;
    to_python(py, x)
}
```

`Arg` takes anything that `numers.asarray` takes, `to_python` gives an array to Python, `guard` runs
a computation under `numers.errstate`, and `to_pyerr` raises a `numers::Error` as numers does.

## License

MIT
