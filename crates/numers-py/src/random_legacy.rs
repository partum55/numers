//! `numers.random.RandomState`, the legacy API, on [`numers::random::RandomState`]. The functions of
//! the module (`seed`, `rand`, ...) are the methods of one instance, made in `numers/random/__init__.py`.
#![forbid(unsafe_code)]

use std::mem::swap;
use std::sync::Mutex;

use pyo3::exceptions::{PyDeprecationWarning, PyRuntimeWarning, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyInt, PyList, PyTuple, PyType};

use numers::random::{BitGenerator, LAM_MAX, RandomState};
use numers::{Array, DType};

use crate::array::{PyArray, result};
use crate::convert::to_array_kept;
use crate::dtype::to_dtype;
use crate::ffi::shared_mut;
use crate::random::{
    F, I, PyBitGenerator, PyMt19937, Size, arr, bit_generator_of, bound, in_place, int_like,
    legacy_state, lock, restore, rng_name, sample, shuffle_items, shuffle_masked, state_dict,
    weights,
};

type Obj<'py> = Bound<'py, PyAny>;
type Draw = PyResult<Py<PyAny>>;

/// `numpy.random.RandomState`. Threads may share it: each call holds the lock of its bit generator.
#[pyclass(name = "RandomState", module = "numers.random", subclass, frozen)]
pub struct PyRandomState {
    bit_generator: Mutex<Py<PyBitGenerator>>,
    /// The cached normal draw; only touched under the lock of the bit generator.
    gauss: Mutex<Option<f64>>,
}

impl PyRandomState {
    fn bits(&self, py: Python<'_>) -> Py<PyBitGenerator> {
        lock(&self.bit_generator).clone_ref(py)
    }

    /// Runs `f` on the core state with this instance's cached normal draw in it.
    fn run<T: Send>(
        &self,
        py: Python<'_>,
        op: &str,
        f: impl FnOnce(&mut RandomState) -> numers::Result<T> + Send,
    ) -> PyResult<T> {
        self.bits(py).get().run(py, op, |state| {
            let mut gauss = lock(&self.gauss);
            swap(&mut state.gauss, &mut gauss);
            let out = f(state);
            swap(&mut state.gauss, &mut gauss);
            out
        })
    }

    fn draw(
        &self,
        py: Python<'_>,
        op: &str,
        size: Option<Size>,
        f: impl FnOnce(&mut RandomState, Option<&[usize]>) -> numers::Result<Array> + Send,
    ) -> Draw {
        let size = size.map(|s| s.0);
        let a = self.run(py, op, |r| f(r, size.as_deref()))?;
        sample(py, a, size.is_none())
    }
}

#[pymethods]
impl PyRandomState {
    #[classattr]
    #[allow(non_upper_case_globals)]
    const _poisson_lam_max: f64 = LAM_MAX;

    #[new]
    #[pyo3(signature = (seed=None))]
    fn new(py: Python<'_>, seed: Option<Obj<'_>>) -> PyResult<Self> {
        let bits = match seed {
            Some(s) if s.is_instance_of::<PyBitGenerator>() || s.is_instance_of::<PyType>() => {
                bit_generator_of(&s)?
            }
            seed => {
                let mt = Bound::new(py, PyMt19937::new(py, None)?)?.into_super();
                if seed.is_some() {
                    mt.get().legacy_seed(py, seed.as_ref())?;
                }
                mt.unbind()
            }
        };
        Ok(PyRandomState {
            bit_generator: Mutex::new(bits),
            gauss: Mutex::new(None),
        })
    }

    #[getter]
    fn _bit_generator(&self, py: Python<'_>) -> Py<PyBitGenerator> {
        self.bits(py)
    }

    /// `numpy.random.set_bit_generator`, for the instance behind the module's functions.
    fn _set_bit_generator(&self, bitgen: &Obj<'_>) -> PyResult<()> {
        *lock(&self.bit_generator) = bit_generator_of(bitgen)?;
        self.run(bitgen.py(), "set_bit_generator", |r| {
            r.gauss = None;
            Ok(())
        })
    }

    fn __str__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let bits = slf.get().bits(slf.py()).bind(slf.py()).get_type();
        Ok(format!("{}({})", slf.get_type().name()?, bits.name()?))
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        Ok(format!(
            "{} at 0x{:X}",
            Self::__str__(slf)?,
            slf.as_ptr() as usize
        ))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let (py, s) = (slf.py(), slf.get());
        (slf.get_type(), (s.bits(py),), s.get_state(py, false)?).into_pyobject(py)
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Obj<'py>> {
        self.get_state(py, false)
    }

    fn __setstate__(&self, state: &Obj<'_>) -> PyResult<()> {
        self.set_state(state)
    }

    /// Reseeds the generator.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.seed.html
    #[pyo3(signature = (seed=None))]
    fn seed(&self, py: Python<'_>, seed: Option<&Obj<'_>>) -> PyResult<()> {
        let bits = self.bits(py);
        if !bits.bind(py).is_instance_of::<PyMt19937>() {
            return Err(PyTypeError::new_err(
                "can only re-seed a MT19937 BitGenerator",
            ));
        }
        bits.get().legacy_seed(py, seed)?;
        self.run(py, "seed", |r| {
            r.gauss = None;
            Ok(())
        })
    }

    /// The internal state of the generator.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.get_state.html
    #[pyo3(signature = (legacy=true))]
    fn get_state<'py>(&self, py: Python<'py>, legacy: bool) -> PyResult<Obj<'py>> {
        let (rng, gauss) = self.run(py, "get_state", |r| Ok((r.generator.rng.clone(), r.gauss)))?;
        let d = state_dict(py, &rng)?;
        let (has_gauss, gauss) = (i32::from(gauss.is_some()), gauss.unwrap_or(0.0));
        if legacy && matches!(rng, BitGenerator::Mt19937(_)) {
            let st = d.as_any().get_item("state")?;
            let (key, pos) = (st.get_item("key")?, st.get_item("pos")?);
            let t = (rng_name(&rng), key, pos, has_gauss, gauss).into_pyobject(py)?;
            return Ok(t.into_any());
        }
        if legacy {
            let msg = c"get_state and legacy can only be used with the MT19937 BitGenerator. To silence this warning, set `legacy` to False.";
            PyErr::warn(py, &py.get_type::<PyRuntimeWarning>(), msg, 1)?;
        }
        d.set_item("has_gauss", has_gauss)?;
        d.set_item("gauss", gauss)?;
        Ok(d.into_any())
    }

    /// Sets the internal state of the generator.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.set_state.html
    fn set_state(&self, state: &Obj<'_>) -> PyResult<()> {
        let py = state.py();
        let state = if let Ok(d) = state.cast::<PyDict>() {
            if !d.contains("bit_generator")? || !d.contains("state")? {
                return Err(PyValueError::new_err("state dictionary is not valid."));
            }
            state.clone()
        } else if let Ok(t) = state.cast::<PyTuple>() {
            legacy_state(t)?
        } else if let Ok(l) = state.cast::<PyList>() {
            legacy_state(&l.to_tuple())?
        } else {
            return Err(PyTypeError::new_err("state must be a dict or a tuple."));
        };
        let gauss: f64 = state.call_method1("get", ("gauss", 0.0))?.extract()?;
        let has_gauss: i64 = state.call_method1("get", ("has_gauss", 0))?.extract()?;
        let mut rng = self.bits(py).get().rng(py);
        restore(&mut rng, &state)?;
        self.run(py, "set_state", |r| {
            r.generator.rng = rng;
            r.gauss = (has_gauss != 0).then_some(gauss);
            Ok(())
        })
    }

    /// Uniform floats over [0, 1).
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.random.html
    #[pyo3(signature = (size=None))]
    fn random(&self, py: Python<'_>, size: Option<Size>) -> Draw {
        self.random_sample(py, size)
    }

    /// Uniform samples over [0, 1) of the given shape.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.rand.html
    #[pyo3(signature = (*args))]
    fn rand(&self, py: Python<'_>, args: Vec<Obj<'_>>) -> Draw {
        self.random_sample(py, dims(args)?)
    }

    /// Standard normal samples of the given shape.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.randn.html
    #[pyo3(signature = (*args))]
    fn randn(&self, py: Python<'_>, args: Vec<Obj<'_>>) -> Draw {
        self.standard_normal(py, dims(args)?)
    }

    /// Random integers from low (inclusive) to high (exclusive).
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.randint.html
    #[pyo3(signature = (low, high=None, size=None, dtype=None))]
    fn randint(
        &self,
        py: Python<'_>,
        low: &Obj<'_>,
        high: Option<&Obj<'_>>,
        size: Option<Size>,
        dtype: Option<&Obj<'_>>,
    ) -> Draw {
        let (lo, hi) = (bound(low)?, high.map(bound).transpose()?);
        let dt = dtype.map(to_dtype).transpose()?.unwrap_or(DType::I64);
        if !dt.is_native() {
            crate::error::deprecated(
                py,
                "Providing a dtype with a non-native byteorder is not supported. If you require \
                 platform-independent byteorder, call byteswap when required.\nIn future version, \
                 providing byteorder will raise ValueError",
            )?;
        }
        let dt = dt.native();
        let sz = size.map(|s| s.0);
        let a = self.run(py, "randint", |r| {
            r.randint(lo.p(), hi.as_ref().map(I::p), sz.as_deref(), dt)
        })?;
        // A Python number for `dtype=int` and `bool`, a numers scalar for other dtypes.
        let builtin =
            dtype.is_none_or(|d| d.is(py.get_type::<PyInt>()) || d.is(py.get_type::<PyBool>()));
        if sz.is_none() && !builtin {
            return result(py, a, None);
        }
        sample(py, a, sz.is_none())
    }

    /// Random integers from low to high, both inclusive.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.random_integers.html
    #[pyo3(signature = (low, high=None, size=None))]
    fn random_integers(
        &self,
        py: Python<'_>,
        low: &Obj<'_>,
        high: Option<&Obj<'_>>,
        size: Option<Size>,
    ) -> Draw {
        let one = 1i64.into_pyobject(py)?.into_any();
        let (low, high) = match high {
            Some(high) => (low, high),
            None => (&one, low),
        };
        let msg =
            format!("This function is deprecated. Please call randint({low}, {high} + 1) instead");
        let msg = std::ffi::CString::new(msg)?;
        PyErr::warn(py, &py.get_type::<PyDeprecationWarning>(), &msg, 1)?;
        let end = py.get_type::<PyInt>().call1((high,))?.add(1)?;
        self.randint(py, low, Some(&end), size, None)
    }

    /// Random bytes.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.bytes.html
    fn bytes<'py>(&self, py: Python<'py>, length: usize) -> PyResult<Bound<'py, PyBytes>> {
        let b = self.run(py, "bytes", |r| {
            numers::memory::fits::<u8>(length)?;
            Ok(r.bytes(length))
        })?;
        Ok(PyBytes::new(py, &b))
    }

    /// A random sample of the given array or range.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.choice.html
    #[pyo3(signature = (a, size=None, replace=true, p=None))]
    fn choice(
        &self,
        py: Python<'_>,
        a: &Obj<'_>,
        size: Option<Size>,
        replace: bool,
        p: Option<&Obj<'_>>,
    ) -> Draw {
        let p = p.map(weights).transpose()?;
        let (one, shape) = (size.is_none(), size.map(|s| s.0).unwrap_or_default());
        if let Some(n) = int_like(a) {
            let r = self.run(py, "choice", |r| {
                r.choice_range(n, &shape, replace, p.as_ref())
            })?;
            return sample(py, r, one);
        }
        let a = to_array_kept(a, None)?.0;
        let r = self.run(py, "choice", |r| r.choice(&a, &shape, replace, p.as_ref()))?;
        if one {
            return result(py, r, None);
        }
        sample(py, r, false)
    }

    /// Shuffles a sequence in place, along an axis.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.shuffle.html
    fn shuffle(&self, py: Python<'_>, x: &Obj<'_>) -> PyResult<()> {
        let perm = |n| self.run(py, "shuffle", |r| r.permutation_range(n));
        if shuffle_masked(x, 0, perm)? {
            return Ok(());
        }
        if let Some(a) = in_place(x)? {
            return self.run(py, "shuffle", |r| r.shuffle(shared_mut(&a)));
        }
        shuffle_items(x, perm)
    }

    /// A randomly permuted sequence or range.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.permutation.html
    fn permutation(&self, py: Python<'_>, x: &Obj<'_>) -> PyResult<PyArray> {
        let r = match int_like(x) {
            Some(n) => {
                let n = usize::try_from(n).unwrap_or(0);
                self.run(py, "permutation", |r| r.permutation_range(n))?
            }
            None => {
                let a = to_array_kept(x, None)?.0;
                self.run(py, "permutation", |r| r.permutation(&a))?
            }
        };
        Ok(PyArray::new(r))
    }

    /// Samples of a multinomial distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.multinomial.html
    #[pyo3(signature = (n, pvals, size=None))]
    fn multinomial(
        &self,
        py: Python<'_>,
        n: &Obj<'_>,
        pvals: &Obj<'_>,
        size: Option<Size>,
    ) -> Draw {
        let n: i64 = py.get_type::<PyInt>().call1((n,))?.extract()?;
        let p = arr(pvals)?;
        if p.ndim() == 0 {
            // `RandomState` says so with another error than `Generator`.
            return Err(PyTypeError::new_err("pvals must be a 1-d sequence"));
        }
        self.draw(py, "multinomial", size, |r, s| r.multinomial(n, &p, s))
    }

    /// Samples of the Dirichlet distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.dirichlet.html
    #[pyo3(signature = (alpha, size=None))]
    fn dirichlet(&self, py: Python<'_>, alpha: &Obj<'_>, size: Option<Size>) -> Draw {
        let a = arr(alpha)?;
        self.draw(py, "dirichlet", size, |r, s| r.dirichlet(&a, s))
    }

    /// Samples of a multivariate normal distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.multivariate_normal.html
    #[pyo3(signature = (mean, cov, size=None, check_valid="warn", tol=1e-8))]
    fn multivariate_normal(
        &self,
        py: Python<'_>,
        mean: &Obj<'_>,
        cov: &Obj<'_>,
        size: Option<Size>,
        check_valid: &str,
        tol: f64,
    ) -> PyResult<PyArray> {
        if !["warn", "raise", "ignore"].contains(&check_valid) {
            return Err(PyValueError::new_err(
                "check_valid must equal 'warn', 'raise', or 'ignore'",
            ));
        }
        let (m, c, sz) = (arr(mean)?, arr(cov)?, size.map(|s| s.0));
        let (x, psd) = self.run(py, "multivariate_normal", |r| {
            r.multivariate_normal(&m, &c, sz.as_deref(), tol)
        })?;
        if !psd && check_valid != "ignore" {
            let msg = c"covariance is not symmetric positive-semidefinite.";
            if check_valid == "raise" {
                return Err(PyValueError::new_err(msg.to_string_lossy()));
            }
            PyErr::warn(py, &py.get_type::<PyRuntimeWarning>(), msg, 1)?;
        }
        Ok(PyArray::new(x))
    }
}

/// The shape that `rand(2, 3)` asks for; `None` for `rand()`.
fn dims(args: Vec<Obj<'_>>) -> PyResult<Option<Size>> {
    if args.is_empty() {
        return Ok(None);
    }
    let one = |d: Obj<'_>| {
        let n: i64 = d.extract()?;
        usize::try_from(n).map_err(|_| PyValueError::new_err("negative dimensions are not allowed"))
    };
    args.into_iter()
        .map(one)
        .collect::<PyResult<_>>()
        .map(|d| Some(Size(d)))
}

/// The distributions: `size=`, and parameters that broadcast.
#[pymethods]
impl PyRandomState {
    /// Samples of the standard normal distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.standard_normal.html
    #[pyo3(signature = (size=None))]
    fn standard_normal(&self, py: Python<'_>, size: Option<Size>) -> Draw {
        self.draw(py, "standard_normal", size, |r, s| r.standard_normal(s))
    }

    /// Samples of the standard exponential distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.standard_exponential.html
    #[pyo3(signature = (size=None))]
    fn standard_exponential(&self, py: Python<'_>, size: Option<Size>) -> Draw {
        self.draw(py, "standard_exponential", size, |r, s| {
            r.standard_exponential(s)
        })
    }

    /// Samples of the standard Cauchy distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.standard_cauchy.html
    #[pyo3(signature = (size=None))]
    fn standard_cauchy(&self, py: Python<'_>, size: Option<Size>) -> Draw {
        self.draw(py, "standard_cauchy", size, |r, s| r.standard_cauchy(s))
    }

    /// Uniform floats over [0, 1).
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.random_sample.html
    #[pyo3(signature = (size=None))]
    fn random_sample(&self, py: Python<'_>, size: Option<Size>) -> Draw {
        self.draw(py, "random_sample", size, |r, s| r.random_sample(s))
    }

    /// Random integers between 0 and the maximum of a C long.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.tomaxint.html
    #[pyo3(signature = (size=None))]
    fn tomaxint(&self, py: Python<'_>, size: Option<Size>) -> Draw {
        self.draw(py, "tomaxint", size, |r, s| r.tomaxint(s))
    }

    /// Samples of a uniform distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.uniform.html
    #[pyo3(signature = (low=F::S(0.0), high=F::S(1.0), size=None))]
    fn uniform(&self, py: Python<'_>, low: F, high: F, size: Option<Size>) -> Draw {
        self.draw(py, "uniform", size, |r, s| r.uniform(low.p(), high.p(), s))
    }

    /// Samples of a normal (Gaussian) distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.normal.html
    #[pyo3(signature = (loc=F::S(0.0), scale=F::S(1.0), size=None))]
    fn normal(&self, py: Python<'_>, loc: F, scale: F, size: Option<Size>) -> Draw {
        self.draw(py, "normal", size, |r, s| r.normal(loc.p(), scale.p(), s))
    }

    /// Samples of a log-normal distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.lognormal.html
    #[pyo3(signature = (mean=F::S(0.0), sigma=F::S(1.0), size=None))]
    fn lognormal(&self, py: Python<'_>, mean: F, sigma: F, size: Option<Size>) -> Draw {
        self.draw(py, "lognormal", size, |r, s| {
            r.lognormal(mean.p(), sigma.p(), s)
        })
    }

    /// Samples of an exponential distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.exponential.html
    #[pyo3(signature = (scale=F::S(1.0), size=None))]
    fn exponential(&self, py: Python<'_>, scale: F, size: Option<Size>) -> Draw {
        self.draw(py, "exponential", size, |r, s| r.exponential(scale.p(), s))
    }

    /// Samples of a standard Gamma distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.standard_gamma.html
    #[pyo3(signature = (shape, size=None))]
    fn standard_gamma(&self, py: Python<'_>, shape: F, size: Option<Size>) -> Draw {
        self.draw(py, "standard_gamma", size, |r, s| {
            r.standard_gamma(shape.p(), s)
        })
    }

    /// Samples of a Gamma distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.gamma.html
    #[pyo3(signature = (shape, scale=F::S(1.0), size=None))]
    fn gamma(&self, py: Python<'_>, shape: F, scale: F, size: Option<Size>) -> Draw {
        self.draw(py, "gamma", size, |r, s| r.gamma(shape.p(), scale.p(), s))
    }

    /// Samples of a Beta distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.beta.html
    #[pyo3(signature = (a, b, size=None))]
    fn beta(&self, py: Python<'_>, a: F, b: F, size: Option<Size>) -> Draw {
        self.draw(py, "beta", size, |r, s| r.beta(a.p(), b.p(), s))
    }

    /// Samples of a chi-square distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.chisquare.html
    #[pyo3(signature = (df, size=None))]
    fn chisquare(&self, py: Python<'_>, df: F, size: Option<Size>) -> Draw {
        self.draw(py, "chisquare", size, |r, s| r.chisquare(df.p(), s))
    }

    /// Samples of a noncentral chi-square distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.noncentral_chisquare.html
    #[pyo3(signature = (df, nonc, size=None))]
    fn noncentral_chisquare(&self, py: Python<'_>, df: F, nonc: F, size: Option<Size>) -> Draw {
        self.draw(py, "noncentral_chisquare", size, |r, s| {
            r.noncentral_chisquare(df.p(), nonc.p(), s)
        })
    }

    /// Samples of an F distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.f.html
    #[pyo3(signature = (dfnum, dfden, size=None))]
    fn f(&self, py: Python<'_>, dfnum: F, dfden: F, size: Option<Size>) -> Draw {
        self.draw(py, "f", size, |r, s| r.f(dfnum.p(), dfden.p(), s))
    }

    /// Samples of a noncentral F distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.noncentral_f.html
    #[pyo3(signature = (dfnum, dfden, nonc, size=None))]
    fn noncentral_f(
        &self,
        py: Python<'_>,
        dfnum: F,
        dfden: F,
        nonc: F,
        size: Option<Size>,
    ) -> Draw {
        self.draw(py, "noncentral_f", size, |r, s| {
            r.noncentral_f(dfnum.p(), dfden.p(), nonc.p(), s)
        })
    }

    /// Samples of a Student's t distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.standard_t.html
    #[pyo3(signature = (df, size=None))]
    fn standard_t(&self, py: Python<'_>, df: F, size: Option<Size>) -> Draw {
        self.draw(py, "standard_t", size, |r, s| r.standard_t(df.p(), s))
    }

    /// Samples of a von Mises distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.vonmises.html
    #[pyo3(signature = (mu, kappa, size=None))]
    fn vonmises(&self, py: Python<'_>, mu: F, kappa: F, size: Option<Size>) -> Draw {
        self.draw(py, "vonmises", size, |r, s| {
            r.vonmises(mu.p(), kappa.p(), s)
        })
    }

    /// Samples of a Pareto II (Lomax) distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.pareto.html
    #[pyo3(signature = (a, size=None))]
    fn pareto(&self, py: Python<'_>, a: F, size: Option<Size>) -> Draw {
        self.draw(py, "pareto", size, |r, s| r.pareto(a.p(), s))
    }

    /// Samples of a Weibull distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.weibull.html
    #[pyo3(signature = (a, size=None))]
    fn weibull(&self, py: Python<'_>, a: F, size: Option<Size>) -> Draw {
        self.draw(py, "weibull", size, |r, s| r.weibull(a.p(), s))
    }

    /// Samples of a power distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.power.html
    #[pyo3(signature = (a, size=None))]
    fn power(&self, py: Python<'_>, a: F, size: Option<Size>) -> Draw {
        self.draw(py, "power", size, |r, s| r.power(a.p(), s))
    }

    /// Samples of a Laplace distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.laplace.html
    #[pyo3(signature = (loc=F::S(0.0), scale=F::S(1.0), size=None))]
    fn laplace(&self, py: Python<'_>, loc: F, scale: F, size: Option<Size>) -> Draw {
        self.draw(py, "laplace", size, |r, s| r.laplace(loc.p(), scale.p(), s))
    }

    /// Samples of a Gumbel distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.gumbel.html
    #[pyo3(signature = (loc=F::S(0.0), scale=F::S(1.0), size=None))]
    fn gumbel(&self, py: Python<'_>, loc: F, scale: F, size: Option<Size>) -> Draw {
        self.draw(py, "gumbel", size, |r, s| r.gumbel(loc.p(), scale.p(), s))
    }

    /// Samples of a logistic distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.logistic.html
    #[pyo3(signature = (loc=F::S(0.0), scale=F::S(1.0), size=None))]
    fn logistic(&self, py: Python<'_>, loc: F, scale: F, size: Option<Size>) -> Draw {
        self.draw(py, "logistic", size, |r, s| {
            r.logistic(loc.p(), scale.p(), s)
        })
    }

    /// Samples of a Rayleigh distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.rayleigh.html
    #[pyo3(signature = (scale=F::S(1.0), size=None))]
    fn rayleigh(&self, py: Python<'_>, scale: F, size: Option<Size>) -> Draw {
        self.draw(py, "rayleigh", size, |r, s| r.rayleigh(scale.p(), s))
    }

    /// Samples of a Wald (inverse Gaussian) distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.wald.html
    #[pyo3(signature = (mean, scale, size=None))]
    fn wald(&self, py: Python<'_>, mean: F, scale: F, size: Option<Size>) -> Draw {
        self.draw(py, "wald", size, |r, s| r.wald(mean.p(), scale.p(), s))
    }

    /// Samples of a triangular distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.triangular.html
    #[pyo3(signature = (left, mode, right, size=None))]
    fn triangular(&self, py: Python<'_>, left: F, mode: F, right: F, size: Option<Size>) -> Draw {
        self.draw(py, "triangular", size, |r, s| {
            r.triangular(left.p(), mode.p(), right.p(), s)
        })
    }

    /// Samples of a Poisson distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.poisson.html
    #[pyo3(signature = (lam=F::S(1.0), size=None))]
    fn poisson(&self, py: Python<'_>, lam: F, size: Option<Size>) -> Draw {
        self.draw(py, "poisson", size, |r, s| r.poisson(lam.p(), s))
    }

    /// Samples of a negative binomial distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.negative_binomial.html
    #[pyo3(signature = (n, p, size=None))]
    fn negative_binomial(&self, py: Python<'_>, n: F, p: F, size: Option<Size>) -> Draw {
        self.draw(py, "negative_binomial", size, |r, s| {
            r.negative_binomial(n.p(), p.p(), s)
        })
    }

    /// Samples of a Zipf distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.zipf.html
    #[pyo3(signature = (a, size=None))]
    fn zipf(&self, py: Python<'_>, a: F, size: Option<Size>) -> Draw {
        self.draw(py, "zipf", size, |r, s| r.zipf(a.p(), s))
    }

    /// Samples of a geometric distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.geometric.html
    #[pyo3(signature = (p, size=None))]
    fn geometric(&self, py: Python<'_>, p: F, size: Option<Size>) -> Draw {
        self.draw(py, "geometric", size, |r, s| r.geometric(p.p(), s))
    }

    /// Samples of a logarithmic series distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.logseries.html
    #[pyo3(signature = (p, size=None))]
    fn logseries(&self, py: Python<'_>, p: F, size: Option<Size>) -> Draw {
        self.draw(py, "logseries", size, |r, s| r.logseries(p.p(), s))
    }

    /// Samples of a binomial distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.binomial.html
    #[pyo3(signature = (n, p, size=None))]
    fn binomial(&self, py: Python<'_>, n: I, p: F, size: Option<Size>) -> Draw {
        self.draw(py, "binomial", size, |r, s| r.binomial(n.p(), p.p(), s))
    }

    /// Samples of a hypergeometric distribution.
    ///
    /// See https://numpy.org/doc/stable/reference/generated/numpy.random.RandomState.hypergeometric.html
    #[pyo3(signature = (ngood, nbad, nsample, size=None))]
    fn hypergeometric(
        &self,
        py: Python<'_>,
        ngood: I,
        nbad: I,
        nsample: I,
        size: Option<Size>,
    ) -> Draw {
        self.draw(py, "hypergeometric", size, |r, s| {
            r.hypergeometric(ngood.p(), nbad.p(), nsample.p(), s)
        })
    }
}
