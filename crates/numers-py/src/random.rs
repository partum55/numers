//! `numers.random`: `Generator`, `PCG64` and `SeedSequence` on the core's NumPy-exact
//! [`numers::random`]. Arguments are converted here; every draw is one core call in [`guard`].
#![forbid(unsafe_code)]

use pyo3::exceptions::{PyRuntimeWarning, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyFloat, PyString, PyTuple};

use numers::random::{IntParam, MvNormMethod, Param};
use numers::{Array, DType, Generator, SeedSequence};

use crate::array::{PyArray, result};
use crate::convert::to_array;
use crate::dtype::to_dtype;
use crate::error::{guard, repr, to_py};
use crate::scalar::builtin;

type Obj<'py> = Bound<'py, PyAny>;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySeedSequence>()?;
    m.add_class::<PyPcg64>()?;
    m.add_class::<PyGenerator>()
}

/// NumPy's `_coerce_to_uint32_array`: an int as little-endian 32-bit words (`[0]` for 0), a
/// string of an int, or a sequence of those, concatenated.
fn words(obj: &Obj<'_>) -> PyResult<Vec<u32>> {
    if obj.is_instance_of::<PyString>() {
        let int = obj.py().import("builtins")?.getattr("int")?;
        return words(&int.call1((obj, 0))?);
    }
    if obj.hasattr("__index__")? {
        let n = obj.call_method0("__index__")?;
        if n.lt(0)? {
            return Err(PyValueError::new_err("expected non-negative integer"));
        }
        let bits: usize = n.call_method0("bit_length")?.extract()?;
        let b = n.call_method1("to_bytes", (bits.div_ceil(32).max(1) * 4, "little"))?;
        let b = b.cast::<PyBytes>()?.as_bytes();
        return Ok(b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect());
    }
    let mut out = Vec::new();
    for item in obj.try_iter().map_err(|_| not_int(obj))? {
        out.extend(words(&item?)?);
    }
    Ok(out)
}

fn not_int(obj: &Obj<'_>) -> PyErr {
    PyTypeError::new_err(format!(
        "SeedSequence expects int or sequence of ints for entropy not {}",
        repr(obj)
    ))
}

/// `numpy.random.SeedSequence`.
#[pyclass(name = "SeedSequence", module = "numers.random")]
pub struct PySeedSequence {
    inner: SeedSequence,
    /// The `entropy` as given (or drawn from the OS), as NumPy reports it.
    entropy: Py<PyAny>,
}

#[pymethods]
impl PySeedSequence {
    #[new]
    #[pyo3(signature = (entropy=None, *, spawn_key=None, pool_size=4, n_children_spawned=0))]
    fn new(
        py: Python<'_>,
        entropy: Option<Obj<'_>>,
        spawn_key: Option<Obj<'_>>,
        pool_size: usize,
        n_children_spawned: u32,
    ) -> PyResult<Self> {
        if pool_size < 4 {
            return Err(PyValueError::new_err(
                "The size of the entropy pool should be at least 4",
            ));
        }
        let key = spawn_key
            .as_ref()
            .map(words)
            .transpose()?
            .unwrap_or_default();
        let given = entropy.as_ref().map(words).transpose()?;
        let mut inner = SeedSequence::from_words(given, key, pool_size);
        inner.n_children_spawned = n_children_spawned;
        let entropy = match entropy {
            Some(e) => e.unbind(),
            None => {
                let v = inner
                    .entropy
                    .iter()
                    .rev()
                    .fold(0u128, |a, &w| (a << 32) | u128::from(w));
                v.into_pyobject(py)?.into_any().unbind()
            }
        };
        Ok(PySeedSequence { inner, entropy })
    }

    #[getter]
    fn entropy(&self, py: Python<'_>) -> Py<PyAny> {
        self.entropy.clone_ref(py)
    }

    #[getter]
    fn spawn_key<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.inner.spawn_key)
    }

    #[getter]
    fn pool_size(&self) -> usize {
        self.inner.pool_size
    }

    #[getter]
    fn n_children_spawned(&self) -> u32 {
        self.inner.n_children_spawned
    }

    #[getter]
    fn pool(&self, py: Python<'_>) -> PyResult<PyArray> {
        let p = self.inner.pool.clone();
        let n = p.len();
        Ok(PyArray::new(guard(py, "pool", || {
            Array::from_vec(p, &[n])
        })?))
    }

    #[getter]
    fn state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("entropy", &self.entropy)?;
        d.set_item("spawn_key", self.spawn_key(py)?)?;
        d.set_item("pool_size", self.inner.pool_size)?;
        d.set_item("n_children_spawned", self.inner.n_children_spawned)?;
        Ok(d)
    }

    #[pyo3(signature = (n_words, dtype=None))]
    fn generate_state(
        &self,
        py: Python<'_>,
        n_words: usize,
        dtype: Option<&Obj<'_>>,
    ) -> PyResult<PyArray> {
        let s = &self.inner;
        let a = match dtype.map(to_dtype).transpose()?.unwrap_or(DType::U32) {
            DType::U32 => guard(py, "generate_state", || {
                Array::from_vec(s.generate_state_u32(n_words), &[n_words])
            })?,
            DType::U64 => guard(py, "generate_state", || {
                Array::from_vec(s.generate_state_u64(n_words), &[n_words])
            })?,
            _ => return Err(PyValueError::new_err("only support uint32 or uint64")),
        };
        Ok(PyArray::new(a))
    }

    fn spawn(&mut self, py: Python<'_>, n_children: usize) -> Vec<PySeedSequence> {
        let kids = self.inner.spawn(n_children);
        kids.into_iter()
            .map(|inner| PySeedSequence {
                inner,
                entropy: self.entropy.clone_ref(py),
            })
            .collect()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let mut s = format!(
            "SeedSequence(\n    entropy={},\n",
            repr(self.entropy.bind(py))
        );
        if !self.inner.spawn_key.is_empty() {
            s += &format!("    spawn_key={},\n", repr(self.spawn_key(py)?.as_any()));
        }
        if self.inner.pool_size != 4 {
            s += &format!("    pool_size={},\n", self.inner.pool_size);
        }
        if self.inner.n_children_spawned != 0 {
            s += &format!(
                "    n_children_spawned={},\n",
                self.inner.n_children_spawned
            );
        }
        Ok(s + ")")
    }
}

/// `numpy.random.PCG64`. It owns the core generator that a `Generator` on it draws from.
#[pyclass(name = "PCG64", module = "numers.random")]
pub struct PyPcg64 {
    gen_: Generator,
    seed_seq: Py<PySeedSequence>,
}

impl PyPcg64 {
    fn from_seq(seq: Bound<'_, PySeedSequence>) -> Self {
        let gen_ = Generator::from_seed_sequence(seq.borrow().inner.clone());
        PyPcg64 {
            gen_,
            seed_seq: seq.unbind(),
        }
    }

    fn unseeded(py: Python<'_>) -> PyResult<Self> {
        Ok(Self::from_seq(Bound::new(
            py,
            PySeedSequence::new(py, None, None, 4, 0)?,
        )?))
    }
}

/// A Python int modulo 2**128, as NumPy's `advance` takes it.
fn wrap128(n: &Obj<'_>) -> PyResult<u128> {
    n.call_method0("__index__")?
        .call_method1("__and__", (u128::MAX,))?
        .extract()
}

#[pymethods]
impl PyPcg64 {
    #[new]
    #[pyo3(signature = (seed=None))]
    fn new(py: Python<'_>, seed: Option<Obj<'_>>) -> PyResult<Self> {
        let seq = match seed {
            Some(s) if s.is_instance_of::<PySeedSequence>() => s.cast_into()?,
            s => Bound::new(py, PySeedSequence::new(py, s, None, 4, 0)?)?,
        };
        Ok(Self::from_seq(seq))
    }

    #[getter]
    fn seed_seq(&self, py: Python<'_>) -> Py<PySeedSequence> {
        self.seed_seq.clone_ref(py)
    }

    #[getter]
    fn state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let r = &self.gen_.rng;
        let inner = PyDict::new(py);
        inner.set_item("state", r.state)?;
        inner.set_item("inc", r.inc)?;
        let d = PyDict::new(py);
        d.set_item("bit_generator", "PCG64")?;
        d.set_item("state", inner)?;
        d.set_item("has_uint32", i32::from(r.has_uint32))?;
        d.set_item("uinteger", r.uinteger)?;
        Ok(d)
    }

    #[setter]
    fn set_state(&mut self, value: &Obj<'_>) -> PyResult<()> {
        if !value.is_instance_of::<PyDict>() {
            return Err(PyTypeError::new_err("state must be a dict"));
        }
        let name: String = value.get_item("bit_generator")?.extract()?;
        if name != "PCG64" {
            return Err(PyValueError::new_err("state must be for a PCG64 PRNG"));
        }
        let st = value.get_item("state")?;
        let r = &mut self.gen_.rng;
        r.state = st.get_item("state")?.extract()?;
        r.inc = st.get_item("inc")?.extract()?;
        r.has_uint32 = value.get_item("has_uint32")?.extract::<i64>()? != 0;
        r.uinteger = value.get_item("uinteger")?.extract()?;
        Ok(())
    }

    fn advance<'py>(slf: Bound<'py, Self>, delta: &Obj<'_>) -> PyResult<Bound<'py, Self>> {
        let d = wrap128(delta)?;
        slf.borrow_mut().gen_.rng.advance(d);
        Ok(slf)
    }

    #[pyo3(signature = (jumps=None))]
    fn jumped(&self, py: Python<'_>, jumps: Option<&Obj<'_>>) -> PyResult<Self> {
        let jumps = jumps.map_or(Ok(1), wrap128)?;
        // As NumPy: a fresh, unseeded bit generator given the jumped state.
        let mut next = Self::unseeded(py)?;
        next.gen_ = Generator::from_pcg64(self.gen_.rng.jumped(jumps));
        Ok(next)
    }

    #[pyo3(signature = (size=None, output=true))]
    fn random_raw(
        &mut self,
        py: Python<'_>,
        size: Option<&Obj<'_>>,
        output: bool,
    ) -> PyResult<Py<PyAny>> {
        let sz = shape(size)?;
        let r = &mut self.gen_.rng;
        let a = guard(py, "random_raw", || {
            r.random_raw(sz.as_deref().unwrap_or(&[]))
        })?;
        if !output {
            return Ok(py.None());
        }
        sample(py, a, sz.is_none())
    }

    fn spawn(&self, py: Python<'_>, n_children: usize) -> PyResult<Vec<PyPcg64>> {
        let kids = self.seed_seq.bind(py).borrow_mut().spawn(py, n_children);
        kids.into_iter()
            .map(|s| Ok(Self::from_seq(Bound::new(py, s)?)))
            .collect()
    }
}

/// The shape a `size=` argument gives: `None`, an int or a sequence of ints.
fn shape(size: Option<&Obj<'_>>) -> PyResult<Option<Vec<usize>>> {
    size.map(|s| {
        s.extract::<usize>()
            .map(|n| vec![n])
            .or_else(|_| s.extract::<Vec<usize>>())
    })
    .transpose()
}

/// A draw as NumPy returns it: a Python scalar when no `size` was given and the parameters
/// were scalars, else an array (0-d for `size=()`).
fn sample(py: Python<'_>, a: Array, scalar: bool) -> PyResult<Py<PyAny>> {
    if scalar && a.ndim() == 0 {
        let s = a.get_scalar(&[]).map_err(|e| to_py(py, e, "item"))?;
        return Ok(builtin(py, s)?.unbind());
    }
    Ok(Py::new(py, PyArray::new(a))?.into_any())
}

/// A float parameter: a Python number stays a scalar, anything else becomes an array.
enum F {
    S(f64),
    A(Array),
}

impl F {
    fn p(&self) -> Param<'_> {
        match self {
            F::S(v) => Param::Scalar(*v),
            F::A(a) => Param::Array(a),
        }
    }
}

fn fp(o: &Obj<'_>) -> PyResult<F> {
    if !o.is_instance_of::<PyArray>()
        && let Ok(v) = o.extract::<f64>()
    {
        return Ok(F::S(v));
    }
    Ok(F::A(to_array(o, None)?.0))
}

/// `fp` of an optional argument, `default` when it is missing.
fn fpd(o: Option<&Obj<'_>>, default: f64) -> PyResult<F> {
    o.map_or(Ok(F::S(default)), fp)
}

/// An integer parameter, as [`F`].
enum I {
    S(i64),
    A(Array),
}

impl I {
    fn p(&self) -> IntParam<'_> {
        match self {
            I::S(v) => IntParam::Scalar(*v),
            I::A(a) => IntParam::Array(a),
        }
    }
}

fn ip(o: &Obj<'_>) -> PyResult<I> {
    if !o.is_instance_of::<PyArray>()
        && let Ok(v) = o.extract::<i64>()
    {
        return Ok(I::S(v));
    }
    Ok(I::A(to_array(o, None)?.0))
}

/// An int, numers integer scalar or other `__index__` object that is not an array.
fn int_like(o: &Obj<'_>) -> Option<i64> {
    if o.is_instance_of::<PyArray>() || o.is_instance_of::<PyFloat>() {
        return None;
    }
    o.call_method0("__index__").ok()?.extract().ok()
}

fn arr(o: &Obj<'_>) -> PyResult<Array> {
    Ok(to_array(o, None)?.0)
}

/// `numpy.random.Generator` on a `PCG64`.
#[pyclass(name = "Generator", module = "numers.random")]
pub struct PyGenerator {
    bit_generator: Py<PyPcg64>,
}

impl PyGenerator {
    /// Runs `f` on the core generator of the bit generator.
    fn run<T: Send>(
        &self,
        py: Python<'_>,
        op: &str,
        f: impl FnOnce(&mut Generator) -> numers::Result<T> + Send,
    ) -> PyResult<T> {
        let mut bg = self.bit_generator.bind(py).borrow_mut();
        let g = &mut bg.gen_;
        guard(py, op, || f(g))
    }

    /// A distribution with a `size=` argument.
    fn draw(
        &self,
        py: Python<'_>,
        op: &str,
        size: Option<&Obj<'_>>,
        f: impl FnOnce(&mut Generator, Option<&[usize]>) -> numers::Result<Array> + Send,
    ) -> PyResult<Py<PyAny>> {
        let sz = shape(size)?;
        let a = self.run(py, op, |g| f(g, sz.as_deref()))?;
        sample(py, a, sz.is_none())
    }

    /// `random`, `standard_normal` and `standard_exponential`: `dtype=` and `out=`.
    #[allow(clippy::too_many_arguments)]
    fn floats(
        &self,
        py: Python<'_>,
        op: &str,
        size: Option<&Obj<'_>>,
        dtype: Option<&Obj<'_>>,
        out: Option<Bound<'_, PyArray>>,
        new: fn(&mut Generator, &[usize], DType) -> numers::Result<Array>,
        into: fn(&mut Generator, &Array) -> numers::Result<()>,
    ) -> PyResult<Py<PyAny>> {
        let dt = dtype.map(to_dtype).transpose()?.unwrap_or(DType::F64);
        if let Some(o) = out {
            let a = o.borrow().inner.clone();
            if shape(size)?.is_some_and(|s| s != a.shape()) {
                return Err(PyValueError::new_err(
                    "size must match out.shape when used together",
                ));
            }
            if a.dtype() != dt {
                return Err(PyTypeError::new_err(format!(
                    "Supplied output array has the wrong type. Expected {}, got {}",
                    dt.name(),
                    a.dtype().name()
                )));
            }
            self.run(py, op, |g| into(g, &a))?;
            return Ok(o.into_any().unbind());
        }
        self.draw(py, op, size, move |g, s| new(g, s.unwrap_or(&[]), dt))
    }
}

#[pymethods]
impl PyGenerator {
    #[new]
    fn new(bit_generator: Bound<'_, PyAny>) -> PyResult<Self> {
        let bg = bit_generator.cast_into::<PyPcg64>().map_err(|_| {
            PyTypeError::new_err("Generator needs a numers.random.PCG64 bit generator")
        })?;
        Ok(PyGenerator {
            bit_generator: bg.unbind(),
        })
    }

    #[getter]
    fn bit_generator(&self, py: Python<'_>) -> Py<PyPcg64> {
        self.bit_generator.clone_ref(py)
    }

    fn __repr__(slf: &Bound<'_, Self>) -> String {
        format!("Generator(PCG64) at 0x{:X}", slf.as_ptr() as usize)
    }

    fn spawn(&self, py: Python<'_>, n_children: usize) -> PyResult<Vec<PyGenerator>> {
        let kids = self.bit_generator.borrow(py).spawn(py, n_children)?;
        kids.into_iter()
            .map(|b| {
                Ok(PyGenerator {
                    bit_generator: Py::new(py, b)?,
                })
            })
            .collect()
    }

    #[pyo3(signature = (size=None, dtype=None, out=None))]
    fn random(
        &self,
        py: Python<'_>,
        size: Option<&Obj<'_>>,
        dtype: Option<&Obj<'_>>,
        out: Option<Bound<'_, PyArray>>,
    ) -> PyResult<Py<PyAny>> {
        self.floats(
            py,
            "random",
            size,
            dtype,
            out,
            Generator::random,
            Generator::random_into,
        )
    }

    #[pyo3(signature = (size=None, dtype=None, out=None))]
    fn standard_normal(
        &self,
        py: Python<'_>,
        size: Option<&Obj<'_>>,
        dtype: Option<&Obj<'_>>,
        out: Option<Bound<'_, PyArray>>,
    ) -> PyResult<Py<PyAny>> {
        let (new, into) = (Generator::standard_normal, Generator::standard_normal_into);
        self.floats(py, "standard_normal", size, dtype, out, new, into)
    }

    #[pyo3(signature = (size=None, dtype=None, method="zig", out=None))]
    fn standard_exponential(
        &self,
        py: Python<'_>,
        size: Option<&Obj<'_>>,
        dtype: Option<&Obj<'_>>,
        method: &str,
        out: Option<Bound<'_, PyArray>>,
    ) -> PyResult<Py<PyAny>> {
        if method != "zig" {
            return Err(PyValueError::new_err("numers supports method='zig' only"));
        }
        let (new, into) = (
            Generator::standard_exponential,
            Generator::standard_exponential_into,
        );
        self.floats(py, "standard_exponential", size, dtype, out, new, into)
    }

    #[pyo3(signature = (low, high=None, size=None, dtype=None, endpoint=false))]
    fn integers(
        &self,
        py: Python<'_>,
        low: &Obj<'_>,
        high: Option<&Obj<'_>>,
        size: Option<&Obj<'_>>,
        dtype: Option<&Obj<'_>>,
        endpoint: bool,
    ) -> PyResult<Py<PyAny>> {
        let (lo, hi) = (ip(low)?, high.map(ip).transpose()?);
        let dt = dtype.map(to_dtype).transpose()?.unwrap_or(DType::I64);
        let sz = shape(size)?;
        let a = self.run(py, "integers", |g| {
            g.integers(lo.p(), hi.as_ref().map(I::p), sz.as_deref(), dt, endpoint)
        })?;
        match sz.is_none() && a.ndim() == 0 && dt != DType::Bool {
            true => result(py, a, None),
            false => sample(py, a, sz.is_none()),
        }
    }

    fn bytes<'py>(&self, py: Python<'py>, length: usize) -> PyResult<Bound<'py, PyBytes>> {
        let b = self.run(py, "bytes", |g| Ok(g.bytes(length)))?;
        Ok(PyBytes::new(py, &b))
    }

    #[pyo3(signature = (a, size=None, replace=true, p=None, axis=0, shuffle=true))]
    #[allow(clippy::too_many_arguments)]
    fn choice(
        &self,
        py: Python<'_>,
        a: &Obj<'_>,
        size: Option<&Obj<'_>>,
        replace: bool,
        p: Option<&Obj<'_>>,
        axis: isize,
        shuffle: bool,
    ) -> PyResult<Py<PyAny>> {
        let p = p
            .map(|p| to_array(p, Some(DType::F64)))
            .transpose()?
            .map(|t| t.0);
        let sz = shape(size)?;
        let s = sz.clone().unwrap_or_default();
        if let Some(n) = int_like(a) {
            let n = usize::try_from(n).map_err(|_| {
                PyValueError::new_err("a must be a positive integer unless no samples are taken")
            })?;
            let r = self.run(py, "choice", |g| {
                g.choice_range(n, &s, replace, p.as_ref(), shuffle)
            })?;
            return sample(py, r, sz.is_none());
        }
        let a = arr(a)?;
        let r = self.run(py, "choice", |g| {
            g.choice(&a, &s, replace, p.as_ref(), axis, shuffle)
        })?;
        match sz {
            None => result(py, r, None),
            Some(_) => Ok(Py::new(py, PyArray::new(r))?.into_any()),
        }
    }

    #[pyo3(signature = (x, axis=0))]
    fn permutation(&self, py: Python<'_>, x: &Obj<'_>, axis: isize) -> PyResult<PyArray> {
        let r = match int_like(x) {
            Some(n) => {
                let n = usize::try_from(n)
                    .map_err(|_| PyValueError::new_err("negative dimensions are not allowed"))?;
                self.run(py, "permutation", |g| g.permutation_range(n))?
            }
            None => {
                let a = arr(x)?;
                self.run(py, "permutation", |g| g.permutation(&a, axis))?
            }
        };
        Ok(PyArray::new(r))
    }

    /// Shuffles an array in place along `axis`, or a mutable sequence (a list) along its items.
    #[pyo3(signature = (x, axis=0))]
    fn shuffle(&self, py: Python<'_>, x: &Obj<'_>, axis: isize) -> PyResult<()> {
        if let Ok(a) = x.cast::<PyArray>() {
            let a = a.borrow().inner.clone();
            return self.run(py, "shuffle", |g| g.shuffle(&a, axis));
        }
        if axis != 0 {
            return Err(PyValueError::new_err(
                "Axis argument is only supported on ndarray objects",
            ));
        }
        // The same swaps as on an array: apply the permutation of 0..n they make.
        let n = x.len()?;
        let perm = self
            .run(py, "shuffle", |g| g.permutation_range(n))?
            .to_vec::<i64>()
            .unwrap_or_default();
        let items = perm
            .iter()
            .map(|&i| x.get_item(i))
            .collect::<PyResult<Vec<_>>>()?;
        for (i, item) in items.into_iter().enumerate() {
            x.set_item(i, item)?;
        }
        Ok(())
    }

    #[pyo3(signature = (x, *, axis=None, out=None))]
    fn permuted(
        &self,
        py: Python<'_>,
        x: &Obj<'_>,
        axis: Option<isize>,
        out: Option<Bound<'_, PyArray>>,
    ) -> PyResult<Py<PyAny>> {
        let a = arr(x)?;
        let o = out.as_ref().map(|o| o.borrow().inner.clone());
        let r = self.run(py, "permuted", |g| g.permuted(&a, axis, o.as_ref()))?;
        result(py, r, out)
    }

    // Continuous distributions.

    #[pyo3(signature = (shape, size=None, dtype=None, out=None))]
    fn standard_gamma(
        &self,
        py: Python<'_>,
        shape: &Obj<'_>,
        size: Option<&Obj<'_>>,
        dtype: Option<&Obj<'_>>,
        out: Option<Bound<'_, PyArray>>,
    ) -> PyResult<Py<PyAny>> {
        let k = fp(shape)?;
        let dt = dtype.map(to_dtype).transpose()?.unwrap_or(DType::F64);
        if dt != DType::F64 || out.is_some() {
            return Err(PyTypeError::new_err(
                "numers: standard_gamma supports float64 and no out= yet",
            ));
        }
        self.draw(py, "standard_gamma", size, move |g, s| {
            g.standard_gamma(k.p(), s)
        })
    }

    #[pyo3(signature = (size=None))]
    fn standard_cauchy(&self, py: Python<'_>, size: Option<&Obj<'_>>) -> PyResult<Py<PyAny>> {
        self.draw(py, "standard_cauchy", size, |g, s| {
            g.standard_cauchy(s.unwrap_or(&[]))
        })
    }

    #[pyo3(signature = (df, size=None))]
    fn standard_t(
        &self,
        py: Python<'_>,
        df: &Obj<'_>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let d = fp(df)?;
        self.draw(py, "standard_t", size, move |g, s| g.standard_t(d.p(), s))
    }

    #[pyo3(signature = (loc=None, scale=None, size=None))]
    fn normal(
        &self,
        py: Python<'_>,
        loc: Option<&Obj<'_>>,
        scale: Option<&Obj<'_>>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let (l, sc) = (fpd(loc, 0.0)?, fpd(scale, 1.0)?);
        self.draw(py, "normal", size, move |g, s| g.normal(l.p(), sc.p(), s))
    }

    #[pyo3(signature = (low=None, high=None, size=None))]
    fn uniform(
        &self,
        py: Python<'_>,
        low: Option<&Obj<'_>>,
        high: Option<&Obj<'_>>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let (l, h) = (fpd(low, 0.0)?, fpd(high, 1.0)?);
        self.draw(py, "uniform", size, move |g, s| g.uniform(l.p(), h.p(), s))
    }

    #[pyo3(signature = (scale=None, size=None))]
    fn exponential(
        &self,
        py: Python<'_>,
        scale: Option<&Obj<'_>>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let sc = fpd(scale, 1.0)?;
        self.draw(py, "exponential", size, move |g, s| {
            g.exponential(sc.p(), s)
        })
    }

    #[pyo3(signature = (shape, scale=None, size=None))]
    fn gamma(
        &self,
        py: Python<'_>,
        shape: &Obj<'_>,
        scale: Option<&Obj<'_>>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let (k, sc) = (fp(shape)?, fpd(scale, 1.0)?);
        self.draw(py, "gamma", size, move |g, s| g.gamma(k.p(), sc.p(), s))
    }

    #[pyo3(signature = (a, b, size=None))]
    fn beta(
        &self,
        py: Python<'_>,
        a: &Obj<'_>,
        b: &Obj<'_>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let (a, b) = (fp(a)?, fp(b)?);
        self.draw(py, "beta", size, move |g, s| g.beta(a.p(), b.p(), s))
    }

    #[pyo3(signature = (df, size=None))]
    fn chisquare(
        &self,
        py: Python<'_>,
        df: &Obj<'_>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let d = fp(df)?;
        self.draw(py, "chisquare", size, move |g, s| g.chisquare(d.p(), s))
    }

    #[pyo3(signature = (dfnum, dfden, size=None))]
    fn f(
        &self,
        py: Python<'_>,
        dfnum: &Obj<'_>,
        dfden: &Obj<'_>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let (n, d) = (fp(dfnum)?, fp(dfden)?);
        self.draw(py, "f", size, move |g, s| g.f(n.p(), d.p(), s))
    }

    #[pyo3(signature = (loc=None, scale=None, size=None))]
    fn gumbel(
        &self,
        py: Python<'_>,
        loc: Option<&Obj<'_>>,
        scale: Option<&Obj<'_>>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let (l, sc) = (fpd(loc, 0.0)?, fpd(scale, 1.0)?);
        self.draw(py, "gumbel", size, move |g, s| g.gumbel(l.p(), sc.p(), s))
    }

    #[pyo3(signature = (loc=None, scale=None, size=None))]
    fn laplace(
        &self,
        py: Python<'_>,
        loc: Option<&Obj<'_>>,
        scale: Option<&Obj<'_>>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let (l, sc) = (fpd(loc, 0.0)?, fpd(scale, 1.0)?);
        self.draw(py, "laplace", size, move |g, s| g.laplace(l.p(), sc.p(), s))
    }

    #[pyo3(signature = (loc=None, scale=None, size=None))]
    fn logistic(
        &self,
        py: Python<'_>,
        loc: Option<&Obj<'_>>,
        scale: Option<&Obj<'_>>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let (l, sc) = (fpd(loc, 0.0)?, fpd(scale, 1.0)?);
        self.draw(py, "logistic", size, move |g, s| {
            g.logistic(l.p(), sc.p(), s)
        })
    }

    #[pyo3(signature = (mean=None, sigma=None, size=None))]
    fn lognormal(
        &self,
        py: Python<'_>,
        mean: Option<&Obj<'_>>,
        sigma: Option<&Obj<'_>>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let (m, sg) = (fpd(mean, 0.0)?, fpd(sigma, 1.0)?);
        self.draw(py, "lognormal", size, move |g, s| {
            g.lognormal(m.p(), sg.p(), s)
        })
    }

    #[pyo3(signature = (df, nonc, size=None))]
    fn noncentral_chisquare(
        &self,
        py: Python<'_>,
        df: &Obj<'_>,
        nonc: &Obj<'_>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let (d, n) = (fp(df)?, fp(nonc)?);
        self.draw(py, "noncentral_chisquare", size, move |g, s| {
            g.noncentral_chisquare(d.p(), n.p(), s)
        })
    }

    #[pyo3(signature = (dfnum, dfden, nonc, size=None))]
    fn noncentral_f(
        &self,
        py: Python<'_>,
        dfnum: &Obj<'_>,
        dfden: &Obj<'_>,
        nonc: &Obj<'_>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let (a, b, c) = (fp(dfnum)?, fp(dfden)?, fp(nonc)?);
        self.draw(py, "noncentral_f", size, move |g, s| {
            g.noncentral_f(a.p(), b.p(), c.p(), s)
        })
    }

    #[pyo3(signature = (a, size=None))]
    fn pareto(&self, py: Python<'_>, a: &Obj<'_>, size: Option<&Obj<'_>>) -> PyResult<Py<PyAny>> {
        let a = fp(a)?;
        self.draw(py, "pareto", size, move |g, s| g.pareto(a.p(), s))
    }

    #[pyo3(signature = (a, size=None))]
    fn power(&self, py: Python<'_>, a: &Obj<'_>, size: Option<&Obj<'_>>) -> PyResult<Py<PyAny>> {
        let a = fp(a)?;
        self.draw(py, "power", size, move |g, s| g.power(a.p(), s))
    }

    #[pyo3(signature = (scale=None, size=None))]
    fn rayleigh(
        &self,
        py: Python<'_>,
        scale: Option<&Obj<'_>>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let sc = fpd(scale, 1.0)?;
        self.draw(py, "rayleigh", size, move |g, s| g.rayleigh(sc.p(), s))
    }

    #[pyo3(signature = (left, mode, right, size=None))]
    fn triangular(
        &self,
        py: Python<'_>,
        left: &Obj<'_>,
        mode: &Obj<'_>,
        right: &Obj<'_>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let (l, m, r) = (fp(left)?, fp(mode)?, fp(right)?);
        self.draw(py, "triangular", size, move |g, s| {
            g.triangular(l.p(), m.p(), r.p(), s)
        })
    }

    #[pyo3(signature = (mu, kappa, size=None))]
    fn vonmises(
        &self,
        py: Python<'_>,
        mu: &Obj<'_>,
        kappa: &Obj<'_>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let (m, k) = (fp(mu)?, fp(kappa)?);
        self.draw(py, "vonmises", size, move |g, s| {
            g.vonmises(m.p(), k.p(), s)
        })
    }

    #[pyo3(signature = (mean, scale, size=None))]
    fn wald(
        &self,
        py: Python<'_>,
        mean: &Obj<'_>,
        scale: &Obj<'_>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let (m, sc) = (fp(mean)?, fp(scale)?);
        self.draw(py, "wald", size, move |g, s| g.wald(m.p(), sc.p(), s))
    }

    #[pyo3(signature = (a, size=None))]
    fn weibull(&self, py: Python<'_>, a: &Obj<'_>, size: Option<&Obj<'_>>) -> PyResult<Py<PyAny>> {
        let a = fp(a)?;
        self.draw(py, "weibull", size, move |g, s| g.weibull(a.p(), s))
    }

    #[pyo3(signature = (alpha, size=None))]
    fn dirichlet(
        &self,
        py: Python<'_>,
        alpha: &Obj<'_>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let a = arr(alpha)?;
        self.draw(py, "dirichlet", size, move |g, s| g.dirichlet(&a, s))
    }

    /// `check_valid='warn'` warns and draws anyway, which is `'ignore'` after the warning: the
    /// core checks before it draws, so the failed check leaves the stream untouched.
    #[pyo3(signature = (mean, cov, size=None, check_valid="warn", tol=1e-8, *, method="svd"))]
    #[allow(clippy::too_many_arguments)]
    fn multivariate_normal(
        &self,
        py: Python<'_>,
        mean: &Obj<'_>,
        cov: &Obj<'_>,
        size: Option<&Obj<'_>>,
        check_valid: &str,
        tol: f64,
        method: &str,
    ) -> PyResult<Py<PyAny>> {
        let method = match method {
            "svd" => MvNormMethod::Svd,
            "eigh" => MvNormMethod::Eigh,
            "cholesky" => MvNormMethod::Cholesky,
            _ => {
                return Err(PyValueError::new_err(
                    "method must be one of {'eigh', 'svd', 'cholesky'}",
                ));
            }
        };
        if !["warn", "raise", "ignore"].contains(&check_valid) {
            return Err(PyValueError::new_err(
                "check_valid must equal 'warn', 'raise', or 'ignore'",
            ));
        }
        let (m, c, sz) = (arr(mean)?, arr(cov)?, shape(size)?);
        let draw = |check| {
            let s = sz.as_deref();
            self.run(py, "multivariate_normal", |g| {
                g.multivariate_normal(&m, &c, s, tol, method, check)
            })
        };
        let a = match draw(check_valid != "ignore") {
            Err(e) if check_valid == "warn" && e.is_instance_of::<PyValueError>(py) => {
                let msg = c"covariance is not symmetric positive-semidefinite.";
                PyErr::warn(py, &py.get_type::<PyRuntimeWarning>(), msg, 1)?;
                draw(false)?
            }
            r => r?,
        };
        Ok(Py::new(py, PyArray::new(a))?.into_any())
    }

    // Discrete distributions.

    #[pyo3(signature = (n, p, size=None))]
    fn binomial(
        &self,
        py: Python<'_>,
        n: &Obj<'_>,
        p: &Obj<'_>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let (n, p) = (ip(n)?, fp(p)?);
        self.draw(py, "binomial", size, move |g, s| {
            g.binomial(n.p(), p.p(), s)
        })
    }

    #[pyo3(signature = (n, p, size=None))]
    fn negative_binomial(
        &self,
        py: Python<'_>,
        n: &Obj<'_>,
        p: &Obj<'_>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let (n, p) = (fp(n)?, fp(p)?);
        self.draw(py, "negative_binomial", size, move |g, s| {
            g.negative_binomial(n.p(), p.p(), s)
        })
    }

    #[pyo3(signature = (lam=None, size=None))]
    fn poisson(
        &self,
        py: Python<'_>,
        lam: Option<&Obj<'_>>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let l = fpd(lam, 1.0)?;
        self.draw(py, "poisson", size, move |g, s| g.poisson(l.p(), s))
    }

    #[pyo3(signature = (a, size=None))]
    fn zipf(&self, py: Python<'_>, a: &Obj<'_>, size: Option<&Obj<'_>>) -> PyResult<Py<PyAny>> {
        let a = fp(a)?;
        self.draw(py, "zipf", size, move |g, s| g.zipf(a.p(), s))
    }

    #[pyo3(signature = (p, size=None))]
    fn geometric(
        &self,
        py: Python<'_>,
        p: &Obj<'_>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let p = fp(p)?;
        self.draw(py, "geometric", size, move |g, s| g.geometric(p.p(), s))
    }

    #[pyo3(signature = (ngood, nbad, nsample, size=None))]
    fn hypergeometric(
        &self,
        py: Python<'_>,
        ngood: &Obj<'_>,
        nbad: &Obj<'_>,
        nsample: &Obj<'_>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let (a, b, n) = (ip(ngood)?, ip(nbad)?, ip(nsample)?);
        self.draw(py, "hypergeometric", size, move |g, s| {
            g.hypergeometric(a.p(), b.p(), n.p(), s)
        })
    }

    #[pyo3(signature = (p, size=None))]
    fn logseries(
        &self,
        py: Python<'_>,
        p: &Obj<'_>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let p = fp(p)?;
        self.draw(py, "logseries", size, move |g, s| g.logseries(p.p(), s))
    }

    #[pyo3(signature = (n, pvals, size=None))]
    fn multinomial(
        &self,
        py: Python<'_>,
        n: &Obj<'_>,
        pvals: &Obj<'_>,
        size: Option<&Obj<'_>>,
    ) -> PyResult<Py<PyAny>> {
        let (n, pv) = (ip(n)?, to_array(pvals, Some(DType::F64))?.0);
        self.draw(py, "multinomial", size, move |g, s| {
            g.multinomial(n.p(), &pv, s)
        })
    }

    #[pyo3(signature = (colors, nsample, size=None, method="marginals"))]
    fn multivariate_hypergeometric(
        &self,
        py: Python<'_>,
        colors: &Obj<'_>,
        nsample: i64,
        size: Option<&Obj<'_>>,
        method: &str,
    ) -> PyResult<Py<PyAny>> {
        if method != "marginals" {
            return Err(PyValueError::new_err(
                "numers supports method='marginals' only",
            ));
        }
        let c = arr(colors)?;
        self.draw(py, "multivariate_hypergeometric", size, move |g, s| {
            g.multivariate_hypergeometric(&c, nsample, s)
        })
    }
}
