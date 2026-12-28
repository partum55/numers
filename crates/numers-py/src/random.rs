//! `numers.random`: `Generator`, the bit generators and `SeedSequence` on the core's NumPy-exact
//! [`numers::random`]. Arguments are converted here; every draw is one core call in [`guard`].
//! `RandomState` is in `random_legacy.rs`.
#![forbid(unsafe_code)]

use std::sync::{Mutex, MutexGuard, PoisonError};

use pyo3::exceptions::{
    PyAttributeError, PyNotImplementedError, PyOverflowError, PyRuntimeWarning, PyTypeError,
    PyUserWarning, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyFloat, PyString, PyTuple, PyType};

use numers::ArrayMut;
use numers::random::{
    BitGenerator, IntParam, LAM_MAX, Mt19937, MvNormMethod, Param, Pcg64Dxsm, Philox, RandomState,
    Sfc64,
};
use numers::{Array, DType, Generator, Pcg64, SeedSequence};

use crate::array::{PyArray, result};
use crate::convert::{check_len, shape_of, to_array, to_array_kept};
use crate::dtype::to_dtype;
use crate::error::{guard, repr, to_py};
use crate::ffi::shared_mut;
use crate::scalar::builtin;

type Obj<'py> = Bound<'py, PyAny>;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySeedSequence>()?;
    m.add_class::<PyBitGenerator>()?;
    m.add_class::<PyPcg64>()?;
    m.add_class::<PyMt19937>()?;
    m.add_class::<PyPcg64Dxsm>()?;
    m.add_class::<PyPhilox>()?;
    m.add_class::<PySfc64>()?;
    m.add_class::<PyGenerator>()?;
    m.add_class::<crate::random_legacy::PyRandomState>()
}

/// NumPy's `_coerce_to_uint32_array`: an int as little-endian 32-bit words (`[0]` for 0), a
/// string of an int, or a sequence of those, concatenated.
fn words(obj: &Obj<'_>) -> PyResult<Vec<u32>> {
    if obj.is_instance_of::<PyString>() {
        let int = obj.py().import("builtins")?.getattr("int")?;
        return words(&int.call1((obj, 0))?);
    }
    // An array has `__index__` too, but only a 0-d one is an int.
    if let Ok(n) = obj.call_method0("__index__") {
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
    check_len(obj)?;
    for item in obj.try_iter().map_err(|_| not_int(obj))? {
        let item = item?;
        let nested = !item.is_instance_of::<PyString>() && item.hasattr("__len__")?;
        if nested && item.call_method0("__index__").is_err() {
            return Err(PyTypeError::new_err(
                "SeedSequence does not accept nested sequences.",
            ));
        }
        out.extend(words(&item)?);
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
        guard(py, "SeedSequence", || {
            numers::memory::fits::<u32>(pool_size)
        })?;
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
        guard(py, "generate_state", || {
            numers::memory::fits::<u64>(n_words)
        })?;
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

    fn spawn(slf: &Bound<'_, Self>, n_children: isize) -> PyResult<Vec<PySeedSequence>> {
        let py = slf.py();
        let n = usize::try_from(n_children)
            .map_err(|_| PyValueError::new_err("n_children must be non-negative"))?;
        guard(py, "spawn", || numers::memory::fits::<[u64; 32]>(n))?;
        // Borrowed only here, with the GIL held, so that threads may share the sequence.
        let mut s = slf.borrow_mut();
        if n > (u32::MAX - s.inner.n_children_spawned) as usize {
            return Err(PyOverflowError::new_err("too many children spawned"));
        }
        let kids = s.inner.spawn(n);
        Ok(kids
            .into_iter()
            .map(|inner| PySeedSequence {
                inner,
                entropy: s.entropy.clone_ref(py),
            })
            .collect())
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (Py<PyAny>,))> {
        let (py, s) = (slf.py(), slf.borrow());
        let kwargs = s.state(py)?;
        kwargs.del_item("entropy")?;
        let partial = py.import("functools")?.getattr("partial")?;
        let make = partial.call((slf.get_type(),), Some(&kwargs))?;
        Ok((make, (s.entropy(py),)))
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

/// The base of the bit generators. It owns the core state that every `Generator` and
/// `RandomState` on it draws from, behind the lock that NumPy calls `lock`.
#[pyclass(name = "BitGenerator", module = "numers.random", subclass, frozen)]
pub struct PyBitGenerator {
    /// A `Generator` and room for the normal draw that the `RandomState` in use has cached.
    core: Mutex<RandomState>,
    /// `None` after legacy seeding.
    seed_seq: Mutex<Option<Py<PySeedSequence>>>,
}

pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl PyBitGenerator {
    fn from_seed<B: Into<BitGenerator>>(
        py: Python<'_>,
        seed: Option<Obj<'_>>,
        make: impl Fn(SeedSequence) -> B,
    ) -> PyResult<Self> {
        let seq = match seed {
            Some(s) if s.is_instance_of::<PySeedSequence>() => s.cast_into()?,
            s => Bound::new(py, PySeedSequence::new(py, s, None, 4, 0)?)?,
        };
        let rng = make(seq.borrow().inner.clone());
        Ok(PyBitGenerator {
            core: Mutex::new(RandomState::from_bit_generator(rng)),
            seed_seq: Mutex::new(Some(seq.unbind())),
        })
    }

    /// Runs `f` on the core state. The lock is only ever waited for without the GIL, so threads
    /// that share a bit generator queue up instead of deadlocking.
    pub fn with<T: Send>(&self, py: Python<'_>, f: impl FnOnce(&mut RandomState) -> T + Send) -> T {
        py.detach(|| f(&mut lock(&self.core)))
    }

    pub fn rng(&self, py: Python<'_>) -> BitGenerator {
        self.with(py, |s| s.generator.rng.clone())
    }

    pub fn set_rng(&self, py: Python<'_>, rng: BitGenerator) {
        self.with(py, |s| s.generator.rng = rng);
    }

    /// NumPy's `_legacy_seeding`, for a MT19937.
    pub fn legacy_seed(&self, py: Python<'_>, seed: Option<&Obj<'_>>) -> PyResult<()> {
        self.set_rng(py, legacy_mt19937(py, seed)?.into());
        *lock(&self.seed_seq) = None;
        Ok(())
    }

    /// A `size=` draw of `f` for the operation `op`.
    pub fn run<T: Send>(
        &self,
        py: Python<'_>,
        op: &str,
        f: impl FnOnce(&mut RandomState) -> numers::Result<T> + Send,
    ) -> PyResult<T> {
        guard(py, op, || f(&mut lock(&self.core)))
    }
}

/// `jumped`, as NumPy: a fresh, unseeded bit generator given the jumped state.
fn jump<'py, T: pyo3::PyClass<BaseType = PyBitGenerator>>(
    slf: &Bound<'py, T>,
    f: impl FnOnce(BitGenerator) -> PyResult<BitGenerator>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = slf.py();
    let rng = f(slf.as_super().get().rng(py))?;
    let next = slf.as_any().get_type().call0()?;
    next.cast::<PyBitGenerator>()?.get().set_rng(py, rng);
    Ok(next)
}

/// The state `numpy.random.seed(seed)` gives: an int, an array of ints, or `None` for the OS.
fn legacy_mt19937(py: Python<'_>, seed: Option<&Obj<'_>>) -> PyResult<Mt19937> {
    let Some(seed) = seed else {
        let mut mt = Mt19937::from_seed_sequence(SeedSequence::from_words(None, Vec::new(), 4));
        mt.seed_seq = None;
        return Ok(mt);
    };
    let seed = match seed.call_method0("squeeze") {
        Ok(s) => s,
        Err(_) => seed.clone(),
    };
    if let Ok(n) = seed.call_method0("__index__") {
        let n = n
            .extract()
            .map_err(|_| PyValueError::new_err("Seed must be between 0 and 2**32 - 1"))?;
        return Ok(Mt19937::from_seed(n));
    }
    let a = arr(&seed)?;
    guard(py, "seed", || Mt19937::from_seed_values(&a))
}

/// The name NumPy gives the class of `rng`.
pub fn rng_name(rng: &BitGenerator) -> &'static str {
    match rng {
        BitGenerator::Pcg64(_) => "PCG64",
        BitGenerator::Mt19937(_) => "MT19937",
        BitGenerator::Pcg64Dxsm(_) => "PCG64DXSM",
        BitGenerator::Philox(_) => "Philox",
        BitGenerator::Sfc64(_) => "SFC64",
    }
}

/// `BitGenerator.state`.
pub fn state_dict<'py>(py: Python<'py>, rng: &BitGenerator) -> PyResult<Bound<'py, PyDict>> {
    let (d, inner) = (PyDict::new(py), PyDict::new(py));
    d.set_item("bit_generator", rng_name(rng))?;
    d.set_item("state", &inner)?;
    let words = |v: &[u64]| {
        let a = guard(py, "state", || Array::from_vec(v.to_vec(), &[v.len()]))?;
        Py::new(py, PyArray::new(a))
    };
    let half = |has: bool, value: u32| {
        d.set_item("has_uint32", i32::from(has))?;
        d.set_item("uinteger", value)
    };
    match rng {
        BitGenerator::Pcg64(r) => {
            inner.set_item("state", r.state)?;
            inner.set_item("inc", r.inc)?;
            half(r.has_uint32, r.uinteger)?;
        }
        BitGenerator::Pcg64Dxsm(r) => {
            inner.set_item("state", r.state)?;
            inner.set_item("inc", r.inc)?;
            half(r.has_uint32, r.uinteger)?;
        }
        BitGenerator::Sfc64(r) => {
            inner.set_item("state", words(&r.state)?)?;
            half(r.has_uint32, r.uinteger)?;
        }
        BitGenerator::Philox(r) => {
            inner.set_item("counter", words(&r.counter)?)?;
            inner.set_item("key", words(&r.key)?)?;
            d.set_item("buffer", words(&r.buffer)?)?;
            d.set_item("buffer_pos", r.buffer_pos)?;
            half(r.has_uint32, r.uinteger)?;
        }
        BitGenerator::Mt19937(r) => {
            let (key, pos) = r.state();
            let key = guard(py, "state", || Array::from_vec(key.to_vec(), &[key.len()]))?;
            inner.set_item("key", Py::new(py, PyArray::new(key))?)?;
            inner.set_item("pos", pos)?;
        }
    }
    Ok(d)
}

/// Puts a [`state_dict`] back into `rng`.
pub fn restore(rng: &mut BitGenerator, value: &Obj<'_>) -> PyResult<()> {
    if !value.is_instance_of::<PyDict>() {
        return Err(PyTypeError::new_err("state must be a dict"));
    }
    let name = value.call_method1("get", ("bit_generator", ""))?;
    if !name.eq(rng_name(rng))? {
        return Err(PyValueError::new_err(format!(
            "state must be for a {} PRNG",
            rng_name(rng)
        )));
    }
    let st = value.get_item("state")?;
    let half = || -> PyResult<(bool, u32)> {
        let has = value.get_item("has_uint32")?.extract::<i64>()? != 0;
        Ok((has, value.get_item("uinteger")?.extract()?))
    };
    match rng {
        BitGenerator::Pcg64(r) => {
            r.state = st.get_item("state")?.extract()?;
            r.inc = st.get_item("inc")?.extract()?;
            (r.has_uint32, r.uinteger) = half()?;
        }
        BitGenerator::Pcg64Dxsm(r) => {
            r.state = st.get_item("state")?.extract()?;
            r.inc = st.get_item("inc")?.extract()?;
            (r.has_uint32, r.uinteger) = half()?;
        }
        BitGenerator::Sfc64(r) => {
            r.state = state_words(&st.get_item("state")?)?;
            (r.has_uint32, r.uinteger) = half()?;
        }
        BitGenerator::Philox(r) => {
            r.counter = state_words(&st.get_item("counter")?)?;
            r.key = state_words(&st.get_item("key")?)?;
            r.buffer = state_words(&value.get_item("buffer")?)?;
            let pos: i64 = value.get_item("buffer_pos")?.extract()?;
            r.buffer_pos = usize::try_from(pos)
                .ok()
                .filter(|p| (1..=4).contains(p))
                .ok_or_else(|| PyValueError::new_err("buffer_pos must be between 1 and 4"))?;
            (r.has_uint32, r.uinteger) = half()?;
        }
        BitGenerator::Mt19937(r) => {
            let (key, pos) = (arr(&st.get_item("key")?)?, st.get_item("pos")?);
            let pos = usize::try_from(pos.extract::<i64>()?).unwrap_or(usize::MAX);
            guard(value.py(), "state", || {
                let key = key.astype(DType::U32)?.to_vec::<u32>();
                r.set_state(&key.expect("uint32"), pos)
            })?;
        }
    }
    Ok(())
}

fn u64s(a: &Array) -> numers::Result<Vec<u64>> {
    Ok(a.astype(DType::U64)?.to_vec().expect("uint64"))
}

/// `N` words of the state of a bit generator.
fn state_words<const N: usize>(v: &Obj<'_>) -> PyResult<[u64; N]> {
    let a = arr(v)?;
    guard(v.py(), "state", || u64s(&a))?
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("state must have {N} elements")))
}

/// A Python int modulo 2**128, as NumPy's `advance` takes it.
fn wrap128(n: &Obj<'_>) -> PyResult<u128> {
    n.call_method0("__index__")?
        .call_method1("__and__", (u128::MAX,))?
        .extract()
}

#[pymethods]
impl PyBitGenerator {
    #[new]
    #[pyo3(signature = (seed=None))]
    fn new(seed: Option<&Obj<'_>>) -> PyResult<Self> {
        let _ = seed;
        Err(PyNotImplementedError::new_err(
            "BitGenerator is a base class and cannot be instantized",
        ))
    }

    #[getter]
    fn seed_seq(&self, py: Python<'_>) -> Option<Py<PySeedSequence>> {
        lock(&self.seed_seq).as_ref().map(|s| s.clone_ref(py))
    }

    fn __getstate__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyDict>, Option<Py<PySeedSequence>>)> {
        Ok((self.state(py)?, self.seed_seq(py)))
    }

    #[getter]
    fn state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        state_dict(py, &self.rng(py))
    }

    #[setter]
    fn set_state(&self, value: &Obj<'_>) -> PyResult<()> {
        let mut rng = self.rng(value.py());
        match value.cast::<PyTuple>() {
            Ok(t) => restore(&mut rng, &legacy_state(t)?)?,
            Err(_) => restore(&mut rng, value)?,
        }
        self.set_rng(value.py(), rng);
        Ok(())
    }

    #[pyo3(signature = (size=None, output=true))]
    fn random_raw(
        &self,
        py: Python<'_>,
        size: Option<&Obj<'_>>,
        output: bool,
    ) -> PyResult<Py<PyAny>> {
        let sz = shape(size)?;
        let a = self.run(py, "random_raw", |s| {
            s.generator.rng.random_raw(sz.as_deref().unwrap_or(&[]))
        })?;
        if !output {
            return Ok(py.None());
        }
        sample(py, a, sz.is_none())
    }

    fn spawn<'py>(slf: &Bound<'py, Self>, n_children: isize) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let py = slf.py();
        let seq = slf.get().seed_seq(py).ok_or_else(|| {
            PyTypeError::new_err("The underlying SeedSequence does not implement spawning.")
        })?;
        let kids = PySeedSequence::spawn(seq.bind(py), n_children)?;
        kids.into_iter()
            .map(|s| slf.get_type().call1((s,)))
            .collect()
    }

    /// Pickles the state and the seed sequence, as NumPy.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let (py, s) = (slf.py(), slf.get());
        (slf.get_type(), (0,), (s.state(py)?, s.seed_seq(py))).into_pyobject(py)
    }

    fn __setstate__(&self, state: (Obj<'_>, Option<Py<PySeedSequence>>)) -> PyResult<()> {
        *lock(&self.seed_seq) = state.1;
        self.set_state(&state.0)
    }
}

/// `("MT19937", key, pos, has_gauss, gauss)` as a dict.
pub fn legacy_state<'py>(t: &Bound<'py, PyTuple>) -> PyResult<Obj<'py>> {
    if !t.get_item(0)?.eq("MT19937")? || !matches!(t.len(), 3 | 5) {
        return Err(PyValueError::new_err(
            "set_state can only be used with legacy MT19937 state instances.",
        ));
    }
    let (d, inner) = (PyDict::new(t.py()), PyDict::new(t.py()));
    inner.set_item("key", t.get_item(1)?)?;
    inner.set_item("pos", t.get_item(2)?)?;
    d.set_item("bit_generator", "MT19937")?;
    d.set_item("state", inner)?;
    if t.len() == 5 {
        d.set_item("has_gauss", t.get_item(3)?)?;
        d.set_item("gauss", t.get_item(4)?)?;
    }
    Ok(d.into_any())
}

/// `numpy.random.PCG64`.
#[pyclass(name = "PCG64", module = "numers.random", extends = PyBitGenerator, subclass, frozen)]
pub struct PyPcg64;

#[pymethods]
impl PyPcg64 {
    #[new]
    #[pyo3(signature = (seed=None))]
    fn new(py: Python<'_>, seed: Option<Obj<'_>>) -> PyResult<PyClassInitializer<Self>> {
        let base = PyBitGenerator::from_seed(py, seed, Pcg64::from_seed_sequence)?;
        Ok(PyClassInitializer::from(base).add_subclass(PyPcg64))
    }

    fn advance<'py>(slf: Bound<'py, Self>, delta: &Obj<'_>) -> PyResult<Bound<'py, Self>> {
        let d = wrap128(delta)?;
        slf.as_super().get().with(slf.py(), |s| {
            if let BitGenerator::Pcg64(r) = &mut s.generator.rng {
                r.advance(d);
            }
        });
        Ok(slf)
    }

    /// A copy of the bit generator whose state is `jumps` jumps ahead.
    #[pyo3(signature = (jumps=None))]
    fn jumped<'py>(
        slf: &Bound<'py, Self>,
        jumps: Option<&Obj<'py>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        jump(slf, |rng| match rng {
            BitGenerator::Pcg64(r) => Ok(r.jumped(jumps.map_or(Ok(1), wrap128)?).into()),
            other => Ok(other),
        })
    }
}

/// `numpy.random.MT19937`.
#[pyclass(name = "MT19937", module = "numers.random", extends = PyBitGenerator, subclass, frozen)]
pub struct PyMt19937;

#[pymethods]
impl PyMt19937 {
    #[new]
    #[pyo3(signature = (seed=None))]
    pub fn new(py: Python<'_>, seed: Option<Obj<'_>>) -> PyResult<PyClassInitializer<Self>> {
        let base = PyBitGenerator::from_seed(py, seed, Mt19937::from_seed_sequence)?;
        Ok(PyClassInitializer::from(base).add_subclass(PyMt19937))
    }

    fn _legacy_seeding(slf: &Bound<'_, Self>, seed: Option<&Obj<'_>>) -> PyResult<()> {
        slf.as_super().get().legacy_seed(slf.py(), seed)
    }

    /// A copy of the bit generator whose state is `jumps` jumps ahead.
    #[pyo3(signature = (jumps=None))]
    fn jumped<'py>(
        slf: &Bound<'py, Self>,
        jumps: Option<&Obj<'py>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        jump(slf, |rng| match rng {
            BitGenerator::Mt19937(r) => {
                let n: i64 = jumps.map_or(Ok(1), |j| j.extract())?;
                Ok(r.jumped(usize::try_from(n).unwrap_or(0)).into())
            }
            other => Ok(other),
        })
    }
}

/// `numpy.random.PCG64DXSM`.
#[pyclass(name = "PCG64DXSM", module = "numers.random", extends = PyBitGenerator, subclass, frozen)]
pub struct PyPcg64Dxsm;

#[pymethods]
impl PyPcg64Dxsm {
    #[new]
    #[pyo3(signature = (seed=None))]
    fn new(py: Python<'_>, seed: Option<Obj<'_>>) -> PyResult<PyClassInitializer<Self>> {
        let base = PyBitGenerator::from_seed(py, seed, Pcg64Dxsm::from_seed_sequence)?;
        Ok(PyClassInitializer::from(base).add_subclass(PyPcg64Dxsm))
    }

    /// Steps `delta` draws ahead.
    fn advance<'py>(slf: Bound<'py, Self>, delta: &Obj<'_>) -> PyResult<Bound<'py, Self>> {
        let d = wrap128(delta)?;
        slf.as_super().get().with(slf.py(), |s| {
            if let BitGenerator::Pcg64Dxsm(r) = &mut s.generator.rng {
                r.advance(d);
            }
        });
        Ok(slf)
    }

    /// A copy of the bit generator whose state is `jumps` jumps ahead.
    #[pyo3(signature = (jumps=None))]
    fn jumped<'py>(
        slf: &Bound<'py, Self>,
        jumps: Option<&Obj<'py>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        jump(slf, |rng| match rng {
            BitGenerator::Pcg64Dxsm(r) => Ok(r.jumped(jumps.map_or(Ok(1), wrap128)?).into()),
            other => Ok(other),
        })
    }
}

/// `numpy.random.SFC64`.
#[pyclass(name = "SFC64", module = "numers.random", extends = PyBitGenerator, subclass, frozen)]
pub struct PySfc64;

#[pymethods]
impl PySfc64 {
    #[new]
    #[pyo3(signature = (seed=None))]
    fn new(py: Python<'_>, seed: Option<Obj<'_>>) -> PyResult<PyClassInitializer<Self>> {
        let base = PyBitGenerator::from_seed(py, seed, Sfc64::from_seed_sequence)?;
        Ok(PyClassInitializer::from(base).add_subclass(PySfc64))
    }
}

/// `numpy.random.Philox`.
#[pyclass(name = "Philox", module = "numers.random", extends = PyBitGenerator, subclass, frozen)]
pub struct PyPhilox;

/// `N` words, the least significant first, of an int that fits them or of an array of `N` ints.
fn int_or_words<const N: usize>(name: &str, v: &Obj<'_>) -> PyResult<[u64; N]> {
    let py = v.py();
    if let Ok(n) = v.call_method0("__index__") {
        let bytes = n.call_method1("to_bytes", (8 * N, "little"));
        let bytes: Vec<u8> = bytes
            .map_err(|_| {
                PyValueError::new_err(format!(
                    "{name} must be positive and less than 2**{}.",
                    64 * N
                ))
            })?
            .extract()?;
        let mut out = [0; N];
        for (w, b) in out.iter_mut().zip(bytes.as_chunks::<8>().0) {
            *w = u64::from_le_bytes(*b);
        }
        return Ok(out);
    }
    let a = arr(v)?;
    if a.shape() != [N] {
        return Err(PyValueError::new_err(format!(
            "{name} must have {N} elements when using array form"
        )));
    }
    guard(py, name, || u64s(&a)).map(|v| v.try_into().expect("N elements"))
}

#[pymethods]
impl PyPhilox {
    #[new]
    #[pyo3(signature = (seed=None, counter=None, key=None))]
    fn new(
        py: Python<'_>,
        seed: Option<Obj<'_>>,
        counter: Option<&Obj<'_>>,
        key: Option<&Obj<'_>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        if seed.is_some() && key.is_some() {
            return Err(PyValueError::new_err("seed and key cannot be both used"));
        }
        let counter = counter.map_or(Ok([0; 4]), |c| int_or_words("counter", c))?;
        let key = key.map(|k| int_or_words("key", k)).transpose()?;
        let base = PyBitGenerator::from_seed(py, seed, |seq| match key {
            Some(key) => Philox::new(counter, key),
            None => {
                let mut rng = Philox::from_seed_sequence(seq);
                rng.counter = counter;
                rng
            }
        })?;
        if key.is_some() {
            *lock(&base.seed_seq) = None;
        }
        Ok(PyClassInitializer::from(base).add_subclass(PyPhilox))
    }

    /// Adds `delta` to the 256-bit counter.
    fn advance<'py>(slf: Bound<'py, Self>, delta: &Obj<'_>) -> PyResult<Bound<'py, Self>> {
        let below = slf.py().eval(c"(1 << 256) - 1", None, None)?;
        let d = delta
            .call_method0("__index__")?
            .call_method1("__and__", (below,))?;
        let d = int_or_words("delta", &d)?;
        slf.as_super().get().with(slf.py(), |s| {
            if let BitGenerator::Philox(r) = &mut s.generator.rng {
                r.advance(d);
            }
        });
        Ok(slf)
    }

    /// A copy of the bit generator whose state is `jumps` jumps ahead.
    #[pyo3(signature = (jumps=None))]
    fn jumped<'py>(
        slf: &Bound<'py, Self>,
        jumps: Option<&Obj<'py>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        jump(slf, |rng| match rng {
            BitGenerator::Philox(r) => Ok(r.jumped(jumps.map_or(Ok(1), wrap128)?).into()),
            other => Ok(other),
        })
    }
}

/// The bit generator given to `Generator` or `RandomState`.
pub fn bit_generator_of(obj: &Obj<'_>) -> PyResult<Py<PyBitGenerator>> {
    if obj.is_instance_of::<PyType>() {
        return Err(PyValueError::new_err(
            "Invalid bit generator. The bit generator must be instantized.",
        ));
    }
    // The name of its class, as in NumPy's old pickles.
    if let Ok(name) = obj.cast::<PyString>()
        && let Ok(class) = obj.py().import("numers.random")?.getattr(name)
        && class
            .cast::<PyType>()
            .is_ok_and(|c| c.is_subclass_of::<PyBitGenerator>().unwrap_or(false))
    {
        return Ok(class.call0()?.cast_into::<PyBitGenerator>()?.unbind());
    }
    match obj.cast::<PyBitGenerator>() {
        Ok(b) => Ok(b.clone().unbind()),
        Err(_) => Err(PyAttributeError::new_err(format!(
            "{} is not a numers.random bit generator",
            repr(obj)
        ))),
    }
}

/// The shape a `size=` argument gives: `None`, an int or a sequence of ints.
fn shape(size: Option<&Obj<'_>>) -> PyResult<Option<Vec<usize>>> {
    size.map(shape_of).transpose()
}

/// A `size=` argument that is not `None`, for `RandomState`'s signatures.
pub struct Size(pub Vec<usize>);

impl<'py> FromPyObject<'_, 'py> for Size {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        shape_of(&obj).map(Size)
    }
}

/// A draw as NumPy returns it: a Python scalar when no `size` was given and the parameters
/// were scalars, else an array (0-d for `size=()`).
pub fn sample(py: Python<'_>, a: Array, scalar: bool) -> PyResult<Py<PyAny>> {
    if scalar && a.ndim() == 0 {
        let s = a.get_scalar(&[]).map_err(|e| to_py(py, e, "item"))?;
        return Ok(builtin(py, s)?.unbind());
    }
    Ok(Py::new(py, PyArray::new(a))?.into_any())
}

/// A float parameter: a Python number stays a scalar, anything else becomes an array.
pub enum F {
    S(f64),
    A(Array),
}

impl<'py> FromPyObject<'_, 'py> for F {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        fp(&obj)
    }
}

impl F {
    pub fn p(&self) -> Param<'_> {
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
    match to_array(o, None) {
        // A list with `2**64` in it is one of floats here.
        Err(e) if e.is_instance_of::<PyOverflowError>(o.py()) => Ok(F::A(floats(o)?)),
        a => Ok(F::A(a?.0)),
    }
}

/// `fp` of an optional argument, `default` when it is missing.
fn fpd(o: Option<&Obj<'_>>, default: f64) -> PyResult<F> {
    o.map_or(Ok(F::S(default)), fp)
}

/// An integer parameter, as [`F`].
pub enum I {
    S(i128),
    A(Array),
    /// A sequence with numbers that no integer dtype holds.
    Wide(Vec<i128>, [usize; 1]),
}

impl<'py> FromPyObject<'_, 'py> for I {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        ip(&obj)
    }
}

impl I {
    pub fn p(&self) -> IntParam<'_> {
        match self {
            I::S(v) => IntParam::Wide(*v),
            I::A(a) => IntParam::Array(a),
            I::Wide(v, shape) => IntParam::WideArray(v, shape),
        }
    }
}

/// Python floats, also in a list, are truncated; an array must hold integers.
fn ip(o: &Obj<'_>) -> PyResult<I> {
    let is_array = o.is_instance_of::<PyArray>() || o.hasattr("__array_interface__")?;
    if is_array {
        ints(o, false)
    } else {
        ints(o, true)
    }
}

/// A bound of `randint` or `integers`, which truncate float arrays too.
pub fn bound(o: &Obj<'_>) -> PyResult<I> {
    ints(o, true)
}

fn ints(o: &Obj<'_>, truncate: bool) -> PyResult<I> {
    if !o.is_instance_of::<PyArray>()
        && let Ok(v) = o.extract::<i128>()
    {
        return Ok(I::S(v));
    }
    let a = match to_array(o, None) {
        Ok(a) => a.0,
        // `-2**63 - 1` or `2**64` in a list is out of bounds or an open end, not a bad array.
        Err(e) if e.is_instance_of::<PyOverflowError>(o.py()) => {
            let v: Vec<i128> = o.extract().map_err(|_| e)?;
            let shape = [v.len()];
            return Ok(I::Wide(v, shape));
        }
        Err(e) => return Err(e),
    };
    Ok(I::A(if truncate && a.dtype().kind_char() == 'f' {
        guard(o.py(), "astype", || a.astype(DType::I64))?
    } else {
        a
    }))
}

/// An int, numers integer scalar or other `__index__` object that is not an array.
pub fn int_like(o: &Obj<'_>) -> Option<i64> {
    if o.is_instance_of::<PyArray>() || o.is_instance_of::<PyFloat>() {
        return None;
    }
    o.call_method0("__index__").ok()?.extract().ok()
}

pub fn arr(o: &Obj<'_>) -> PyResult<Array> {
    Ok(to_array(o, None)?.0)
}

/// `p` of `choice`, cast to `float64` as NumPy casts it. `float16` and `float32` keep their dtype,
/// which sets how close to 1 the sum has to be.
pub fn weights(p: &Obj<'_>) -> PyResult<Array> {
    match arr(p) {
        Ok(a) if matches!(a.dtype(), DType::F16 | DType::F32) => Ok(a),
        _ => floats(p),
    }
}

/// `o` as `float64`. What no dtype holds (`None`, `Fraction`, `2**64`) is read number by number, as
/// NumPy casts objects: `None` is NaN.
fn floats(o: &Obj<'_>) -> PyResult<Array> {
    match to_array(o, Some(DType::F64)) {
        Ok(a) => Ok(a.0),
        Err(e) => {
            let each: Vec<Option<f64>> = o.extract().map_err(|_| e)?;
            let values: Vec<f64> = each.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect();
            let shape = [values.len()];
            guard(o.py(), "asarray", || Array::from_vec(values, &shape))
        }
    }
}

/// Shuffles the items of a mutable sequence with the permutation of `0..n` that `perm` draws:
/// the same swaps as on an array.
pub fn shuffle_items(x: &Obj<'_>, perm: impl FnOnce(usize) -> PyResult<Array>) -> PyResult<()> {
    let (py, n) = (x.py(), x.len()?);
    if !x.is_instance(&py.import("collections.abc")?.getattr("Sequence")?)? {
        let msg = format!(
            "you are shuffling a '{}' object which is not a subclass of 'Sequence'; `shuffle` is \
             not guaranteed to behave correctly. E.g., non-numpy array/tensor objects with view \
             semantics may contain duplicates after shuffling.",
            x.get_type().name()?
        );
        let msg = std::ffi::CString::new(msg).expect("no NUL in a type name");
        PyErr::warn(py, &py.get_type::<PyUserWarning>(), &msg, 1)?;
    }
    let perm = perm(n)?.to_vec::<i64>().unwrap_or_default();
    let items = perm
        .iter()
        .map(|&i| x.get_item(i))
        .collect::<PyResult<Vec<_>>>()?;
    for (i, item) in items.into_iter().enumerate() {
        x.set_item(i, item)?;
    }
    Ok(())
}

/// Shuffles a masked array along `axis`, its mask with it; `perm` as in [`shuffle_items`].
pub fn shuffle_masked(
    x: &Obj<'_>,
    axis: isize,
    perm: impl FnOnce(usize) -> PyResult<Array>,
) -> PyResult<bool> {
    if !x.is_instance_of::<PyArray>() || crate::ufunc::hook(x).is_none() {
        return Ok(false);
    }
    let x = x.call_method1("swapaxes", (0, axis))?;
    let mixed = x.get_item(PyArray::new(perm(x.len()?)?))?;
    x.set_item(x.py().Ellipsis(), mixed)?;
    Ok(true)
}

/// The array that `x` is or shares memory with, for shuffling in place.
pub fn in_place(x: &Obj<'_>) -> PyResult<Option<Array>> {
    if x.is_instance_of::<PyArray>() || x.hasattr("__array_interface__")? {
        return Ok(Some(to_array_kept(x, None)?.0));
    }
    Ok(None)
}

/// The array of an `out=` argument, checked against `size=` and `dtype=`.
fn out_array(o: &Bound<'_, PyArray>, size: Option<&Obj<'_>>, dt: DType) -> PyResult<Array> {
    let a = o.borrow().inner.clone();
    if !(a.is_c_contiguous() || a.is_f_contiguous()) {
        return Err(PyValueError::new_err(
            "Supplied output array is not contiguous, writable or aligned.",
        ));
    }
    if shape(size)?.is_some_and(|s| s != a.shape()) {
        return Err(PyValueError::new_err(
            "size must match out.shape when used together",
        ));
    }
    if !a.dtype().is_native() {
        return Err(PyValueError::new_err(
            "Supplied output array must be contiguous, writable, aligned, and in machine byte-order.",
        ));
    }
    if a.dtype() != dt {
        return Err(PyTypeError::new_err(format!(
            "Supplied output array has the wrong type. Expected {}, got {}",
            dt.name(),
            a.dtype().name()
        )));
    }
    Ok(a)
}

/// `numpy.random.Generator` on any of the bit generators.
#[pyclass(name = "Generator", module = "numers.random", subclass, frozen)]
pub struct PyGenerator {
    bit_generator: Py<PyBitGenerator>,
}

impl PyGenerator {
    /// Runs `f` on the core generator of the bit generator.
    fn run<T: Send>(
        &self,
        py: Python<'_>,
        op: &str,
        f: impl FnOnce(&mut Generator) -> numers::Result<T> + Send,
    ) -> PyResult<T> {
        let bg = self.bit_generator.bind(py).get();
        bg.run(py, op, |s| f(&mut s.generator))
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
        into: fn(&mut Generator, ArrayMut<'_>) -> numers::Result<()>,
    ) -> PyResult<Py<PyAny>> {
        let dt = dtype.map(to_dtype).transpose()?.unwrap_or(DType::F64);
        if let Some(o) = out {
            let a = out_array(&o, size, dt)?;
            self.run(py, op, |g| into(g, shared_mut(&a)))?;
            return Ok(o.into_any().unbind());
        }
        self.draw(py, op, size, move |g, s| new(g, s.unwrap_or(&[]), dt))
    }
}

#[pymethods]
impl PyGenerator {
    #[classattr]
    #[allow(non_upper_case_globals)]
    const _poisson_lam_max: f64 = LAM_MAX;

    #[new]
    fn new(bit_generator: &Obj<'_>) -> PyResult<Self> {
        Ok(PyGenerator {
            bit_generator: bit_generator_of(bit_generator)?,
        })
    }

    #[getter]
    fn bit_generator(&self, py: Python<'_>) -> Py<PyBitGenerator> {
        self.bit_generator.clone_ref(py)
    }

    fn __str__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let bg = slf.get().bit_generator.bind(slf.py()).get_type();
        Ok(format!("{}({})", slf.get_type().name()?, bg.name()?))
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        Ok(format!(
            "{} at 0x{:X}",
            Self::__str__(slf)?,
            slf.as_ptr() as usize
        ))
    }

    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> (Bound<'py, PyType>, (Py<PyBitGenerator>,), Option<()>) {
        // NumPy's third part, the state, which lives in the bit generator.
        (slf.get_type(), (slf.get().bit_generator(slf.py()),), None)
    }

    /// New independent generators.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.spawn.html
    fn spawn<'py>(slf: &Bound<'py, Self>, n_children: isize) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let bg = slf.get().bit_generator.bind(slf.py());
        PyBitGenerator::spawn(bg, n_children)?
            .into_iter()
            .map(|b| slf.get_type().call1((b,)))
            .collect()
    }

    /// Uniform floats over [0, 1).
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.random.html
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

    /// Samples of the standard normal distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.standard_normal.html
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

    /// Samples of the standard exponential distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.standard_exponential.html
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
            // As NumPy, for any other name.
            let (new, into) = (
                Generator::standard_exponential_inv,
                Generator::standard_exponential_inv_into,
            );
            return self.floats(py, "standard_exponential", size, dtype, out, new, into);
        }
        let (new, into) = (
            Generator::standard_exponential,
            Generator::standard_exponential_into,
        );
        self.floats(py, "standard_exponential", size, dtype, out, new, into)
    }

    /// Random integers from low (inclusive) to high (exclusive).
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.integers.html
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
        let (lo, hi) = (bound(low)?, high.map(bound).transpose()?);
        let dt = dtype.map(to_dtype).transpose()?.unwrap_or(DType::I64);
        let sz = shape(size)?;
        let a = self.run(py, "integers", |g| {
            g.integers(lo.p(), hi.as_ref().map(I::p), sz.as_deref(), dt, endpoint)
        })?;
        // A Python number for `dtype=int` and `bool`, a numers scalar for the others.
        let builtin = dtype.is_some_and(|d| {
            d.is(py.get_type::<pyo3::types::PyInt>()) || d.is(py.get_type::<pyo3::types::PyBool>())
        });
        match sz.is_none() && a.ndim() == 0 && !builtin {
            true => result(py, a, None),
            false => sample(py, a, sz.is_none()),
        }
    }

    /// Random bytes.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.bytes.html
    fn bytes<'py>(&self, py: Python<'py>, length: usize) -> PyResult<Bound<'py, PyBytes>> {
        let b = self.run(py, "bytes", |g| {
            numers::memory::fits::<u8>(length)?;
            Ok(g.bytes(length))
        })?;
        Ok(PyBytes::new(py, &b))
    }

    /// A random sample of the given array or range.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.choice.html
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
        let p = p.map(weights).transpose()?;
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
        let a = to_array_kept(a, None)?.0;
        let r = self.run(py, "choice", |g| {
            g.choice(&a, &s, replace, p.as_ref(), axis, shuffle)
        })?;
        match sz {
            None => result(py, r, None),
            Some(_) => Ok(Py::new(py, PyArray::new(r))?.into_any()),
        }
    }

    /// A randomly permuted sequence or range.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.permutation.html
    #[pyo3(signature = (x, axis=0))]
    fn permutation(&self, py: Python<'_>, x: &Obj<'_>, axis: isize) -> PyResult<PyArray> {
        let r = match int_like(x) {
            Some(n) => {
                let n = usize::try_from(n)
                    .map_err(|_| PyValueError::new_err("negative dimensions are not allowed"))?;
                self.run(py, "permutation", |g| g.permutation_range(n))?
            }
            None => {
                let a = to_array_kept(x, None)?.0;
                self.run(py, "permutation", |g| g.permutation(&a, axis))?
            }
        };
        Ok(PyArray::new(r))
    }

    /// Shuffles an array in place along `axis`, or a mutable sequence (a list) along its items.
    #[pyo3(signature = (x, axis=0))]
    fn shuffle(&self, py: Python<'_>, x: &Obj<'_>, axis: isize) -> PyResult<()> {
        let perm = |n| self.run(py, "shuffle", |g| g.permutation_range(n));
        if shuffle_masked(x, axis, perm)? {
            return Ok(());
        }
        if let Some(a) = in_place(x)? {
            return self.run(py, "shuffle", |g| g.shuffle(shared_mut(&a), axis));
        }
        if axis != 0 {
            return Err(PyNotImplementedError::new_err(
                "Axis argument is only supported on ndarray objects",
            ));
        }
        shuffle_items(x, perm)
    }

    /// The array with each slice along an axis shuffled independently.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.permuted.html
    #[pyo3(signature = (x, *, axis=None, out=None))]
    fn permuted(
        &self,
        py: Python<'_>,
        x: &Obj<'_>,
        axis: Option<isize>,
        out: Option<Bound<'_, PyArray>>,
    ) -> PyResult<Py<PyAny>> {
        let a = to_array_kept(x, None)?.0;
        let o = out.as_ref().map(|o| o.borrow().inner.clone());
        let r = self.run(py, "permuted", |g| {
            g.permuted(&a, axis, o.as_ref().map(shared_mut))
        })?;
        result(py, r, out)
    }

    // Continuous distributions.

    /// Samples of a standard Gamma distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.standard_gamma.html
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
        if let Some(o) = out {
            let a = out_array(&o, size, dt)?;
            self.run(py, "standard_gamma", |g| {
                g.standard_gamma_into(k.p(), shared_mut(&a))
            })?;
            return Ok(o.into_any().unbind());
        }
        self.draw(py, "standard_gamma", size, move |g, s| match dt {
            DType::F64 => g.standard_gamma(k.p(), s),
            DType::F32 => g.standard_gamma_f32(k.p(), s),
            got => Err(numers::Error::IncompatibleDType {
                expected: DType::F64,
                got,
            }),
        })
    }

    /// Samples of the standard Cauchy distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.standard_cauchy.html
    #[pyo3(signature = (size=None))]
    fn standard_cauchy(&self, py: Python<'_>, size: Option<&Obj<'_>>) -> PyResult<Py<PyAny>> {
        self.draw(py, "standard_cauchy", size, |g, s| {
            g.standard_cauchy(s.unwrap_or(&[]))
        })
    }

    /// Samples of a Student's t distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.standard_t.html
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

    /// Samples of a normal (Gaussian) distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.normal.html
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

    /// Samples of a uniform distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.uniform.html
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

    /// Samples of an exponential distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.exponential.html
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

    /// Samples of a Gamma distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.gamma.html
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

    /// Samples of a Beta distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.beta.html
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

    /// Samples of a chi-square distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.chisquare.html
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

    /// Samples of an F distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.f.html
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

    /// Samples of a Gumbel distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.gumbel.html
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

    /// Samples of a Laplace distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.laplace.html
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

    /// Samples of a logistic distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.logistic.html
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

    /// Samples of a log-normal distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.lognormal.html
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

    /// Samples of a noncentral chi-square distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.noncentral_chisquare.html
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

    /// Samples of a noncentral F distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.noncentral_f.html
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

    /// Samples of a Pareto II (Lomax) distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.pareto.html
    #[pyo3(signature = (a, size=None))]
    fn pareto(&self, py: Python<'_>, a: &Obj<'_>, size: Option<&Obj<'_>>) -> PyResult<Py<PyAny>> {
        let a = fp(a)?;
        self.draw(py, "pareto", size, move |g, s| g.pareto(a.p(), s))
    }

    /// Samples of a power distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.power.html
    #[pyo3(signature = (a, size=None))]
    fn power(&self, py: Python<'_>, a: &Obj<'_>, size: Option<&Obj<'_>>) -> PyResult<Py<PyAny>> {
        let a = fp(a)?;
        self.draw(py, "power", size, move |g, s| g.power(a.p(), s))
    }

    /// Samples of a Rayleigh distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.rayleigh.html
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

    /// Samples of a triangular distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.triangular.html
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

    /// Samples of a von Mises distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.vonmises.html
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

    /// Samples of a Wald (inverse Gaussian) distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.wald.html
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

    /// Samples of a Weibull distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.weibull.html
    #[pyo3(signature = (a, size=None))]
    fn weibull(&self, py: Python<'_>, a: &Obj<'_>, size: Option<&Obj<'_>>) -> PyResult<Py<PyAny>> {
        let a = fp(a)?;
        self.draw(py, "weibull", size, move |g, s| g.weibull(a.p(), s))
    }

    /// Samples of the Dirichlet distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.dirichlet.html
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
        if m.dtype().is_complex() || c.dtype().is_complex() {
            return Err(PyTypeError::new_err("mean and cov must not be complex"));
        }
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

    /// Samples of a binomial distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.binomial.html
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

    /// Samples of a negative binomial distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.negative_binomial.html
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

    /// Samples of a Poisson distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.poisson.html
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

    /// Samples of a Zipf distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.zipf.html
    #[pyo3(signature = (a, size=None))]
    fn zipf(&self, py: Python<'_>, a: &Obj<'_>, size: Option<&Obj<'_>>) -> PyResult<Py<PyAny>> {
        let a = fp(a)?;
        self.draw(py, "zipf", size, move |g, s| g.zipf(a.p(), s))
    }

    /// Samples of a geometric distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.geometric.html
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

    /// Samples of a hypergeometric distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.hypergeometric.html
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

    /// Samples of a logarithmic series distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.logseries.html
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

    /// Samples of a multinomial distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.multinomial.html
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

    /// Samples of a multivariate hypergeometric distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.Generator.multivariate_hypergeometric.html
    #[pyo3(signature = (colors, nsample, size=None, method="marginals"))]
    fn multivariate_hypergeometric(
        &self,
        py: Python<'_>,
        colors: &Obj<'_>,
        nsample: i64,
        size: Option<&Obj<'_>>,
        method: &str,
    ) -> PyResult<Py<PyAny>> {
        let draw = match method {
            "marginals" => Generator::multivariate_hypergeometric,
            "count" => Generator::multivariate_hypergeometric_count,
            _ => {
                return Err(PyValueError::new_err(
                    "method must be \"count\" or \"marginals\".",
                ));
            }
        };
        let mut c = arr(colors)?;
        if c.ndim() != 1 || !(c.is_empty() || c.dtype().is_integer()) {
            return Err(PyValueError::new_err(
                "colors must be a one-dimensional sequence of nonnegative integers",
            ));
        }
        if c.is_empty() {
            c = guard(py, "multivariate_hypergeometric", || c.astype(DType::I64))?;
        }
        self.draw(py, "multivariate_hypergeometric", size, move |g, s| {
            draw(g, &c, nsample, s)
        })
    }
}
