//! `numpy.random.RandomState` with its frozen streams: the same seed gives the numbers NumPy has
//! given since 1.x, for every method.
//!
//! The kernels are ported from NumPy's `legacy-distributions.c` and `mtrand.pyx` (BSD-3-Clause,
//! Copyright (c) 2005-2025, NumPy Developers) and keep their quirks on purpose. Where NumPy's
//! `RandomState` and `Generator` share a routine, so do these.

#![forbid(unsafe_code)]

use std::f64::consts::PI;

use crate::array::ArrayMut;
use crate::random::{
    BitGenerator, Cons, Generator, IntParam, Mt19937, Param, ResolvedF64, SeedSequence, any_of,
    check_counts, check_mean_cov, check_pvals, check_triangle, int_param_shape, kahan_sum, loggam,
    named, param_shape, resolve_all, resolve_f64_param, resolve_i128_param, resolve_sample_shape,
    urns, value_error,
};
use crate::{Array, DType, Error, Item, Result};

/// The legacy generator of `numpy.random.seed`, `rand`, `normal`, ... Distribution methods take
/// scalar or array parameters and `size` as in NumPy (`None` is one draw for each parameter).
///
/// ```
/// use numers::random::RandomState;
/// // np.random.seed(42); np.random.randn(3); np.random.randint(0, 10, 3)
/// let mut rs = RandomState::new(42);
/// let x = rs.standard_normal(Some(&[3]))?;
/// assert!((x.to_vec::<f64>().unwrap()[0] - 0.4967141530112327).abs() < 1e-12);
/// let k = rs.randint(0_i64.into(), Some(10_i64.into()), Some(&[3]), numers::DType::I64)?;
/// assert_eq!(k.to_vec::<i64>().unwrap(), [6, 9, 2]);
/// # Ok::<(), numers::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct RandomState {
    /// The bit generator, in the `Generator` whose routines `RandomState` shares.
    pub generator: Generator,
    /// The second value of the last polar draw, which the next normal draw returns.
    pub gauss: Option<f64>,
}

/// `cumsum(p) / sum(p)`.
pub(crate) fn cdf(p: &[f64]) -> Vec<f64> {
    let mut acc = 0.0;
    let mut cdf: Vec<f64> = p
        .iter()
        .map(|w| {
            acc += w;
            acc
        })
        .collect();
    cdf.iter_mut().for_each(|c| *c /= acc);
    cdf
}

/// A C `(long)x` on x86-64 and AArch64 NumPy builds for the values a draw can overflow to.
fn c_long(x: f64) -> i64 {
    if (i64::MIN as f64..-(i64::MIN as f64)).contains(&x) {
        x as i64
    } else {
        i64::MIN
    }
}

impl RandomState {
    /// `numpy.random.RandomState(seed)` for an integer.
    pub fn new(seed: u32) -> Self {
        Self::from_bit_generator(Mt19937::from_seed(seed))
    }

    /// `numpy.random.RandomState([..])`; `seed` must not be empty.
    pub fn from_seed_array(seed: &[u32]) -> Result<Self> {
        Ok(Self::from_bit_generator(Mt19937::from_seed_array(seed)?))
    }

    /// `numpy.random.RandomState(bit_generator)`.
    pub fn from_bit_generator(rng: impl Into<BitGenerator>) -> Self {
        Self {
            generator: Generator::new(rng),
            gauss: None,
        }
    }

    /// `numpy.random.RandomState()`: seeded by the operating system.
    pub fn from_entropy() -> Self {
        Self::from_bit_generator(Mt19937::from_seed_sequence(SeedSequence::from_words(
            None,
            Vec::new(),
            4,
        )))
    }

    // One draw each, named as in `legacy-distributions.c`.

    fn double(&mut self) -> f64 {
        self.generator.rng.next_f64()
    }

    fn legacy_gauss(&mut self) -> f64 {
        if let Some(g) = self.gauss.take() {
            return g;
        }
        loop {
            let x1 = 2.0 * self.double() - 1.0;
            let x2 = 2.0 * self.double() - 1.0;
            let r2 = x1 * x1 + x2 * x2;
            if r2 < 1.0 && r2 != 0.0 {
                let f = (-2.0 * r2.ln() / r2).sqrt();
                self.gauss = Some(f * x1);
                return f * x2;
            }
        }
    }

    fn legacy_exponential(&mut self) -> f64 {
        -(1.0 - self.double()).ln()
    }

    fn legacy_gamma(&mut self, shape: f64) -> f64 {
        if shape == 1.0 {
            return self.legacy_exponential();
        }
        if shape == 0.0 {
            return 0.0;
        }
        if shape < 1.0 {
            loop {
                let u = self.double();
                let v = self.legacy_exponential();
                if u <= 1.0 - shape {
                    let x = u.powf(1.0 / shape);
                    if x <= v {
                        return x;
                    }
                } else {
                    let y = -((1.0 - u) / shape).ln();
                    let x = (1.0 - shape + shape * y).powf(1.0 / shape);
                    if x <= v + y {
                        return x;
                    }
                }
            }
        }
        let b = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * b).sqrt();
        loop {
            let (x, v) = loop {
                let x = self.legacy_gauss();
                let v = 1.0 + c * x;
                // A NaN shape gives NaN below.
                if v > 0.0 || v.is_nan() {
                    break (x, v);
                }
            };
            let v = v * v * v;
            let u = self.double();
            if v.is_nan() {
                return v;
            }
            if u < 1.0 - 0.0331 * (x * x) * (x * x) || u.ln() < 0.5 * x * x + b * (1.0 - v + v.ln())
            {
                return b * v;
            }
        }
    }

    fn legacy_chisquare(&mut self, df: f64) -> f64 {
        2.0 * self.legacy_gamma(df / 2.0)
    }

    fn legacy_noncentral_chisquare(&mut self, df: f64, nonc: f64) -> f64 {
        if nonc == 0.0 {
            return self.legacy_chisquare(df);
        }
        if 1.0 < df {
            let chi2 = self.legacy_chisquare(df - 1.0);
            let n = self.legacy_gauss() + nonc.sqrt();
            return chi2 + n * n;
        }
        let i = self.generator.legacy_poisson_draw(nonc / 2.0);
        let out = self.legacy_chisquare(df + i.wrapping_mul(2) as f64);
        if nonc.is_nan() { f64::NAN } else { out }
    }

    fn legacy_beta(&mut self, a: f64, b: f64) -> f64 {
        if !(a <= 1.0 && b <= 1.0) {
            let ga = self.legacy_gamma(a);
            let gb = self.legacy_gamma(b);
            return ga / (ga + gb);
        }
        // Johnk's algorithm
        loop {
            let u = self.double();
            let v = self.double();
            let x = u.powf(1.0 / a);
            let y = v.powf(1.0 / b);
            if x + y <= 1.0 {
                if x + y > 0.0 {
                    return x / (x + y);
                }
                let (log_x, log_y) = (u.ln() / a, v.ln() / b);
                let log_m = if log_x > log_y { log_x } else { log_y };
                let (log_x, log_y) = (log_x - log_m, log_y - log_m);
                return (log_x - (log_x.exp() + log_y.exp()).ln()).exp();
            }
        }
    }

    fn legacy_wald(&mut self, mean: f64, scale: f64) -> f64 {
        let mu_2l = mean / (2.0 * scale);
        let y = self.legacy_gauss();
        let y = mean * y * y;
        let x = mean + mu_2l * (y - (4.0 * scale * y + y * y).sqrt());
        let u = self.double();
        if u <= mean / (mean + x) {
            x
        } else {
            mean * mean / x
        }
    }

    fn legacy_vonmises(&mut self, mu: f64, kappa: f64) -> f64 {
        if kappa.is_nan() {
            return f64::NAN;
        }
        if kappa < 1e-8 {
            return PI * (2.0 * self.double() - 1.0);
        }
        let s = if kappa < 1e-5 {
            1.0 / kappa + kappa
        } else {
            let r = 1.0 + (1.0 + 4.0 * kappa * kappa).sqrt();
            let rho = (r - (2.0 * r).sqrt()) / (2.0 * kappa);
            (1.0 + rho * rho) / (2.0 * rho)
        };
        let w = loop {
            let z = (PI * self.double()).cos();
            let w = (1.0 + s * z) / (s + z);
            let y = kappa * (s - w);
            let v = self.double();
            if y * (2.0 - y) - v >= 0.0 || (y / v).ln() + 1.0 - y >= 0.0 {
                break w;
            }
        };
        let u = self.double();
        let mut result = w.acos();
        if u < 0.5 {
            result = -result;
        }
        result += mu;
        let m = (result.abs() + PI) % (2.0 * PI) - PI;
        if result < 0.0 { -m } else { m }
    }

    fn legacy_binomial(&mut self, n: i64, p: f64) -> i64 {
        let mut half = |p: f64| {
            if p * n as f64 <= 30.0 {
                self.generator.binomial_inversion(n, p, (1.0 - p).ln())
            } else {
                self.generator.binomial_btpe(n, p, true)
            }
        };
        if p <= 0.5 { half(p) } else { n - half(1.0 - p) }
    }

    fn legacy_hypergeometric(&mut self, good: i64, bad: i64, sample: i64) -> i64 {
        if sample > 10 {
            return self.legacy_hrua(good, bad, sample);
        }
        if sample <= 0 {
            return 0;
        }
        let d1 = bad + good - sample;
        let d2 = bad.min(good) as f64;
        let (mut y, mut k) = (d2, sample);
        while y > 0.0 {
            let u = self.double();
            y -= (u + y / (d1 + k) as f64).floor();
            k -= 1;
            if k == 0 {
                break;
            }
        }
        let z = (d2 - y) as i64;
        if good > bad { sample - z } else { z }
    }

    /// `random_hypergeometric_hrua`: Stadlober's ratio-of-uniforms method.
    fn legacy_hrua(&mut self, good: i64, bad: i64, sample: i64) -> i64 {
        const D1: f64 = 1.715_527_769_921_413_5;
        const D2: f64 = 0.898_916_162_058_898_8;
        let (mingoodbad, maxgoodbad) = (good.min(bad), good.max(bad));
        let popsize = good + bad;
        let m = sample.min(popsize - sample);
        let d4 = mingoodbad as f64 / popsize as f64;
        let d5 = 1.0 - d4;
        let d6 = m as f64 * d4 + 0.5;
        let d7 =
            ((popsize - m) as f64 * sample as f64 * d4 * d5 / (popsize - 1) as f64 + 0.5).sqrt();
        let d8 = D1 * d7 + D2;
        let d9 = ((m + 1) as f64 * (mingoodbad + 1) as f64 / (popsize + 2) as f64).floor() as i64;
        let logs = |z: i64| {
            loggam((z + 1) as f64)
                + loggam((mingoodbad - z + 1) as f64)
                + loggam((m - z + 1) as f64)
                + loggam((maxgoodbad - m + z + 1) as f64)
        };
        let d10 = logs(d9);
        let d11 = (m.min(mingoodbad) as f64 + 1.0).min((d6 + 16.0 * d7).floor());
        let mut z = loop {
            let x = self.double();
            let y = self.double();
            let w = d6 + d8 * (y - 0.5) / x;
            if w < 0.0 || w >= d11 {
                continue;
            }
            let z = w.floor() as i64;
            let t = d10 - logs(z);
            if x * (4.0 - x) - 3.0 <= t {
                break z;
            }
            if x * (x - t) >= 1.0 {
                continue;
            }
            if 2.0 * x.ln() <= t {
                break z;
            }
        };
        if good > bad {
            z = m - z;
        }
        if m < sample {
            z = good - z;
        }
        z
    }

    fn legacy_zipf(&mut self, a: f64) -> i64 {
        let am1 = a - 1.0;
        let b = 2.0_f64.powf(am1);
        loop {
            let u = 1.0 - self.double();
            let v = self.double();
            let x = u.powf(-1.0 / am1).floor();
            if x > i64::MAX as f64 || x < 1.0 {
                continue;
            }
            let t = (1.0 + 1.0 / x).powf(am1);
            if v * x * (t - 1.0) / (b - 1.0) <= t / b {
                return c_long(x);
            }
        }
    }

    fn legacy_geometric(&mut self, p: f64) -> i64 {
        if p < 1.0 / 3.0 {
            return c_long(((-self.double()).ln_1p() / (1.0 - p).ln()).ceil());
        }
        let (mut x, mut sum, mut prod, q) = (1, p, p, 1.0 - p);
        let u = self.double();
        while u > sum {
            prod *= q;
            sum += prod;
            x += 1;
        }
        x
    }

    fn legacy_logseries(&mut self, p: f64) -> i64 {
        let r = (1.0 - p).ln();
        loop {
            let v = self.double();
            if v >= p {
                return 1;
            }
            let u = self.double();
            let q = 1.0 - (r * u).exp();
            if v <= q * q {
                let result = c_long((1.0 + v.ln() / q.ln()).floor());
                if result < 1 || v == 0.0 {
                    continue;
                }
                return result;
            }
            return if v >= q { 1 } else { 2 };
        }
    }

    /// NumPy's `cont` and `disc`: checks the parameters, broadcasts them, draws.
    fn draw<T: Item, const K: usize>(
        &mut self,
        size: Option<&[usize]>,
        params: [(Param<'_>, &str, Cons); K],
        kernel: impl Fn(&mut Self, [f64; K]) -> T,
    ) -> Result<Array> {
        for (p, name, cons) in &params {
            cons.check(p, name)?;
        }
        let params = params.map(|(p, ..)| p);
        let shape = resolve_sample_shape(&params.each_ref().map(param_shape), size)?;
        let vals = resolve_all(params, &shape)?;
        let n: usize = shape.iter().product();
        let drawn: Vec<T> = match ResolvedF64::same(vals.each_ref()) {
            Some(same) => (0..n).map(|_| kernel(self, same)).collect(),
            None => {
                let one = |i| kernel(self, vals.each_ref().map(|v| v.get(i)));
                (0..n).map(one).collect()
            }
        };
        Array::from_vec(drawn, &shape)
    }

    /// `random_sample(size)`, also `random` and `rand`: uniform in `[0.0, 1.0)`.
    pub fn random_sample(&mut self, size: Option<&[usize]>) -> Result<Array> {
        self.generator.random(size.unwrap_or(&[]), DType::F64)
    }

    /// `randint(low, high, size, dtype)`: integers in `[low, high)`, or `[0, low)` without `high`.
    pub fn randint(
        &mut self,
        low: IntParam<'_>,
        high: Option<IntParam<'_>>,
        size: Option<&[usize]>,
        dtype: DType,
    ) -> Result<Array> {
        self.generator
            .bounded_integers(low, high, size, dtype, false, true)
    }

    /// `tomaxint(size)`: integers in `[0, 2**63)`.
    pub fn tomaxint(&mut self, size: Option<&[usize]>) -> Result<Array> {
        self.draw(size, [], |s, []| (s.generator.rng.next_u64() >> 1) as i64)
    }

    /// `bytes(length)`.
    pub fn bytes(&mut self, length: usize) -> Vec<u8> {
        self.generator.bytes(length)
    }

    /// `shuffle(a)`: shuffles along the first axis, in place.
    pub fn shuffle(&mut self, a: ArrayMut<'_>) -> Result<()> {
        let a = a.get();
        self.generator.shuffle(ArrayMut::alias(a), 0)
    }

    /// `permutation(a)`: a copy shuffled along the first axis.
    pub fn permutation(&mut self, a: &Array) -> Result<Array> {
        self.generator.permutation(a, 0)
    }

    /// `permutation(n)`: `0..n`, shuffled.
    pub fn permutation_range(&mut self, n: usize) -> Result<Array> {
        self.generator.permutation_range(n)
    }

    /// `choice(a, size, replace, p)` from a 1-D array.
    pub fn choice(
        &mut self,
        a: &Array,
        size: &[usize],
        replace: bool,
        p: Option<&Array>,
    ) -> Result<Array> {
        if a.ndim() != 1 {
            return value_error("a must be 1-dimensional");
        }
        if a.is_empty() && !size.contains(&0) {
            return value_error("'a' cannot be empty unless no samples are taken");
        }
        a.take(
            &self.choice_range(a.len() as i64, size, replace, p)?,
            Some(0),
        )
    }

    /// `choice(n, size, replace, p)`: from `0..n`.
    pub fn choice_range(
        &mut self,
        n: i64,
        size: &[usize],
        replace: bool,
        p: Option<&Array>,
    ) -> Result<Array> {
        if n <= 0 && !size.contains(&0) {
            return value_error("a must be greater than 0 unless no samples are taken");
        }
        let pop = usize::try_from(n).unwrap_or(0);
        let weights = p.map(|p| check_weights(p, pop)).transpose()?;
        let k = crate::memory::elements::<i64>(size)?;
        if replace {
            return match weights {
                None => self.randint(0_i64.into(), Some(n.into()), Some(size), DType::I64),
                Some(w) => {
                    let cdf = cdf(&w);
                    self.draw(Some(size), [], |s, []| {
                        let u = s.double();
                        cdf.partition_point(|&c| c <= u) as i64
                    })
                }
            };
        }
        if k > pop {
            return value_error("Cannot take a larger sample than population when 'replace=False'");
        }
        let Some(mut w) = weights else {
            let all = self.permutation_range(pop)?;
            let mut idx = all.values::<i64>()?;
            idx.truncate(k);
            return Array::from_vec(idx, size);
        };
        if w.iter().filter(|&&w| w > 0.0).count() < k {
            return value_error("Fewer non-zero entries in p than size");
        }
        let mut found: Vec<i64> = Vec::with_capacity(k);
        while found.len() < k {
            let draws: Vec<f64> = (found.len()..k).map(|_| self.double()).collect();
            for &i in &found {
                w[i as usize] = 0.0;
            }
            let (cdf, old) = (cdf(&w), found.len());
            let mut seen = std::collections::HashSet::new();
            found.extend(
                (draws.iter().map(|u| cdf.partition_point(|c| c <= u) as i64))
                    .filter(|&i| seen.insert(i)),
            );
            debug_assert!(found.len() > old);
        }
        Array::from_vec(found, size)
    }

    /// Draws from the uniform distribution, as `numpy.random.RandomState.uniform`.
    pub fn uniform(
        &mut self,
        low: Param<'_>,
        high: Param<'_>,
        size: Option<&[usize]>,
    ) -> Result<Array> {
        if any_of([low, high], |[l, h]| !(h - l).is_finite())? {
            return Err(Error::Overflow);
        }
        if !any_of([low, high], |[l, h]| h < l)? {
            return self.generator.uniform(low, high, size); // which takes no others
        }
        let params = [(low, "low", Cons::Any), (high, "high", Cons::Any)];
        self.draw(size, params, |s, [l, h]| l + (h - l) * s.double())
    }

    /// Draws from the standard normal distribution, as `numpy.random.RandomState.standard_normal`.
    pub fn standard_normal(&mut self, size: Option<&[usize]>) -> Result<Array> {
        self.draw(size, [], |s, []| s.legacy_gauss())
    }

    /// Draws from the normal distribution, as `numpy.random.RandomState.normal`.
    pub fn normal(
        &mut self,
        loc: Param<'_>,
        scale: Param<'_>,
        size: Option<&[usize]>,
    ) -> Result<Array> {
        let params = [(loc, "loc", Cons::Any), (scale, "scale", Cons::NonNegative)];
        self.draw(size, params, |s, [l, sc]| l + sc * s.legacy_gauss())
    }

    /// Draws from the log-normal distribution, as `numpy.random.RandomState.lognormal`.
    pub fn lognormal(
        &mut self,
        mean: Param<'_>,
        sigma: Param<'_>,
        size: Option<&[usize]>,
    ) -> Result<Array> {
        let params = [
            (mean, "mean", Cons::Any),
            (sigma, "sigma", Cons::NonNegative),
        ];
        self.draw(size, params, |s, [m, sg]| (m + sg * s.legacy_gauss()).exp())
    }

    /// Draws from the standard exponential distribution, as `numpy.random.RandomState.standard_exponential`.
    pub fn standard_exponential(&mut self, size: Option<&[usize]>) -> Result<Array> {
        self.draw(size, [], |s, []| s.legacy_exponential())
    }

    /// Draws from the exponential distribution, as `numpy.random.RandomState.exponential`.
    pub fn exponential(&mut self, scale: Param<'_>, size: Option<&[usize]>) -> Result<Array> {
        let params = [(scale, "scale", Cons::NonNegative)];
        self.draw(size, params, |s, [sc]| sc * s.legacy_exponential())
    }

    /// Draws from the standard gamma distribution, as `numpy.random.RandomState.standard_gamma`.
    pub fn standard_gamma(&mut self, shape: Param<'_>, size: Option<&[usize]>) -> Result<Array> {
        let params = [(shape, "shape", Cons::NonNegative)];
        self.draw(size, params, |s, [k]| s.legacy_gamma(k))
    }

    /// Draws from the gamma distribution, as `numpy.random.RandomState.gamma`.
    pub fn gamma(
        &mut self,
        shape: Param<'_>,
        scale: Param<'_>,
        size: Option<&[usize]>,
    ) -> Result<Array> {
        let params = [
            (shape, "shape", Cons::NonNegative),
            (scale, "scale", Cons::NonNegative),
        ];
        self.draw(size, params, |s, [k, sc]| sc * s.legacy_gamma(k))
    }

    /// Draws from the beta distribution, as `numpy.random.RandomState.beta`.
    pub fn beta(&mut self, a: Param<'_>, b: Param<'_>, size: Option<&[usize]>) -> Result<Array> {
        let params = [(a, "a", Cons::Positive), (b, "b", Cons::Positive)];
        self.draw(size, params, |s, [a, b]| s.legacy_beta(a, b))
    }

    /// Draws from the chi-square distribution, as `numpy.random.RandomState.chisquare`.
    pub fn chisquare(&mut self, df: Param<'_>, size: Option<&[usize]>) -> Result<Array> {
        let params = [(df, "df", Cons::Positive)];
        self.draw(size, params, |s, [df]| s.legacy_chisquare(df))
    }

    /// Draws from the noncentral chi-square distribution, as `numpy.random.RandomState.noncentral_chisquare`.
    pub fn noncentral_chisquare(
        &mut self,
        df: Param<'_>,
        nonc: Param<'_>,
        size: Option<&[usize]>,
    ) -> Result<Array> {
        let params = [
            (df, "df", Cons::Positive),
            (nonc, "nonc", Cons::NonNegative),
        ];
        self.draw(size, params, |s, [df, nonc]| {
            s.legacy_noncentral_chisquare(df, nonc)
        })
    }

    /// Draws from the F distribution, as `numpy.random.RandomState.f`.
    pub fn f(
        &mut self,
        dfnum: Param<'_>,
        dfden: Param<'_>,
        size: Option<&[usize]>,
    ) -> Result<Array> {
        let params = [
            (dfnum, "dfnum", Cons::Positive),
            (dfden, "dfden", Cons::Positive),
        ];
        self.draw(size, params, |s, [n, d]| {
            let num = s.legacy_chisquare(n) * d;
            num / (s.legacy_chisquare(d) * n)
        })
    }

    /// Draws from the noncentral F distribution, as `numpy.random.RandomState.noncentral_f`.
    pub fn noncentral_f(
        &mut self,
        dfnum: Param<'_>,
        dfden: Param<'_>,
        nonc: Param<'_>,
        size: Option<&[usize]>,
    ) -> Result<Array> {
        let params = [
            (dfnum, "dfnum", Cons::Positive),
            (dfden, "dfden", Cons::Positive),
            (nonc, "nonc", Cons::NonNegative),
        ];
        self.draw(size, params, |s, [n, d, nonc]| {
            let t = s.legacy_noncentral_chisquare(n, nonc) * d;
            t / (s.legacy_chisquare(d) * n)
        })
    }

    /// Draws from the standard Cauchy distribution, as `numpy.random.RandomState.standard_cauchy`.
    pub fn standard_cauchy(&mut self, size: Option<&[usize]>) -> Result<Array> {
        self.draw(size, [], |s, []| {
            let num = s.legacy_gauss();
            num / s.legacy_gauss()
        })
    }

    /// Draws from the Student's t distribution, as `numpy.random.RandomState.standard_t`.
    pub fn standard_t(&mut self, df: Param<'_>, size: Option<&[usize]>) -> Result<Array> {
        self.draw(size, [(df, "df", Cons::Positive)], |s, [df]| {
            let num = s.legacy_gauss();
            let denom = s.legacy_gamma(df / 2.0);
            (df / 2.0).sqrt() * num / denom.sqrt()
        })
    }

    /// Draws from the von Mises distribution, as `numpy.random.RandomState.vonmises`.
    pub fn vonmises(
        &mut self,
        mu: Param<'_>,
        kappa: Param<'_>,
        size: Option<&[usize]>,
    ) -> Result<Array> {
        let params = [(mu, "mu", Cons::Any), (kappa, "kappa", Cons::NonNegative)];
        self.draw(size, params, |s, [mu, k]| s.legacy_vonmises(mu, k))
    }

    /// Draws from the Pareto II (Lomax) distribution, as `numpy.random.RandomState.pareto`.
    pub fn pareto(&mut self, a: Param<'_>, size: Option<&[usize]>) -> Result<Array> {
        self.draw(size, [(a, "a", Cons::Positive)], |s, [a]| {
            (s.legacy_exponential() / a).exp() - 1.0
        })
    }

    /// Draws from the Weibull distribution, as `numpy.random.RandomState.weibull`.
    pub fn weibull(&mut self, a: Param<'_>, size: Option<&[usize]>) -> Result<Array> {
        self.draw(size, [(a, "a", Cons::NonNegative)], |s, [a]| {
            if a == 0.0 {
                return 0.0;
            }
            s.legacy_exponential().powf(1.0 / a)
        })
    }

    /// Draws from the power distribution, as `numpy.random.RandomState.power`.
    pub fn power(&mut self, a: Param<'_>, size: Option<&[usize]>) -> Result<Array> {
        self.draw(size, [(a, "a", Cons::Positive)], |s, [a]| {
            (1.0 - (-s.legacy_exponential()).exp()).powf(1.0 / a)
        })
    }

    /// Draws from the Laplace distribution, as `numpy.random.RandomState.laplace`.
    pub fn laplace(
        &mut self,
        loc: Param<'_>,
        scale: Param<'_>,
        size: Option<&[usize]>,
    ) -> Result<Array> {
        let params = [(loc, "loc", Cons::Any), (scale, "scale", Cons::NonNegative)];
        self.draw(size, params, |s, [l, sc]| {
            loop {
                let u = s.double();
                if u >= 0.5 {
                    return l - sc * (2.0 - u - u).ln();
                } else if u > 0.0 {
                    return l + sc * (u + u).ln();
                }
            }
        })
    }

    /// Draws from the Gumbel distribution, as `numpy.random.RandomState.gumbel`.
    pub fn gumbel(
        &mut self,
        loc: Param<'_>,
        scale: Param<'_>,
        size: Option<&[usize]>,
    ) -> Result<Array> {
        let params = [(loc, "loc", Cons::Any), (scale, "scale", Cons::NonNegative)];
        self.draw(size, params, |s, [l, sc]| {
            loop {
                let u = 1.0 - s.double();
                if u < 1.0 {
                    return l - sc * (-u.ln()).ln();
                }
            }
        })
    }

    /// Draws from the logistic distribution, as `numpy.random.RandomState.logistic`.
    pub fn logistic(
        &mut self,
        loc: Param<'_>,
        scale: Param<'_>,
        size: Option<&[usize]>,
    ) -> Result<Array> {
        let params = [(loc, "loc", Cons::Any), (scale, "scale", Cons::NonNegative)];
        self.draw(size, params, |s, [l, sc]| {
            loop {
                let u = s.double();
                if u > 0.0 {
                    return l + sc * (u / (1.0 - u)).ln();
                }
            }
        })
    }

    /// Draws from the Rayleigh distribution, as `numpy.random.RandomState.rayleigh`.
    pub fn rayleigh(&mut self, scale: Param<'_>, size: Option<&[usize]>) -> Result<Array> {
        let params = [(scale, "scale", Cons::NonNegative)];
        self.draw(size, params, |s, [sc]| {
            sc * (-2.0 * (-s.double()).ln_1p()).sqrt()
        })
    }

    /// Draws from the Wald (inverse Gaussian) distribution, as `numpy.random.RandomState.wald`.
    pub fn wald(
        &mut self,
        mean: Param<'_>,
        scale: Param<'_>,
        size: Option<&[usize]>,
    ) -> Result<Array> {
        let params = [
            (mean, "mean", Cons::Positive),
            (scale, "scale", Cons::Positive),
        ];
        self.draw(size, params, |s, [m, sc]| s.legacy_wald(m, sc))
    }

    /// Draws from the triangular distribution, as `numpy.random.RandomState.triangular`.
    pub fn triangular(
        &mut self,
        left: Param<'_>,
        mode: Param<'_>,
        right: Param<'_>,
        size: Option<&[usize]>,
    ) -> Result<Array> {
        check_triangle(left, mode, right)?;
        let params = [
            (left, "left", Cons::Any),
            (mode, "mode", Cons::Any),
            (right, "right", Cons::Any),
        ];
        self.draw(size, params, |s, [left, mode, right]| {
            let base = right - left;
            let leftbase = mode - left;
            let u = s.double();
            if u <= leftbase / base {
                left + (u * (leftbase * base)).sqrt()
            } else {
                right - ((1.0 - u) * ((right - mode) * base)).sqrt()
            }
        })
    }

    /// Draws from the Poisson distribution, as `numpy.random.RandomState.poisson`.
    pub fn poisson(&mut self, lam: Param<'_>, size: Option<&[usize]>) -> Result<Array> {
        let params = [(lam, "lam", Cons::Poisson)];
        self.draw(size, params, |s, [lam]| {
            s.generator.legacy_poisson_draw(lam)
        })
    }

    /// Draws from the negative binomial distribution, as `numpy.random.RandomState.negative_binomial`.
    pub fn negative_binomial(
        &mut self,
        n: Param<'_>,
        p: Param<'_>,
        size: Option<&[usize]>,
    ) -> Result<Array> {
        let params = [(n, "n", Cons::Positive), (p, "p", Cons::Unit)];
        self.draw(size, params, |s, [n, p]| {
            let y = (1.0 - p) / p * s.legacy_gamma(n);
            s.generator.legacy_poisson_draw(y)
        })
    }

    /// Draws from the Zipf distribution, as `numpy.random.RandomState.zipf`.
    pub fn zipf(&mut self, a: Param<'_>, size: Option<&[usize]>) -> Result<Array> {
        self.draw(size, [(a, "a", Cons::AboveOne)], |s, [a]| s.legacy_zipf(a))
    }

    /// Draws from the geometric distribution, as `numpy.random.RandomState.geometric`.
    pub fn geometric(&mut self, p: Param<'_>, size: Option<&[usize]>) -> Result<Array> {
        let params = [(p, "p", Cons::UnitNotZero)];
        self.draw(size, params, |s, [p]| s.legacy_geometric(p))
    }

    /// Draws from the logarithmic series distribution, as `numpy.random.RandomState.logseries`.
    pub fn logseries(&mut self, p: Param<'_>, size: Option<&[usize]>) -> Result<Array> {
        let params = [(p, "p", Cons::UnitNotOne)];
        self.draw(size, params, |s, [p]| s.legacy_logseries(p))
    }

    /// Draws from the binomial distribution, as `numpy.random.RandomState.binomial`.
    pub fn binomial(
        &mut self,
        n: IntParam<'_>,
        p: Param<'_>,
        size: Option<&[usize]>,
    ) -> Result<Array> {
        check_counts(&[&n])?;
        Cons::Unit.check(&p, "p")?;
        let shape = resolve_sample_shape(&[param_shape(&p), int_param_shape(&n)], size)?;
        let ps = resolve_f64_param(p, &shape, |_| true)?;
        let ns = resolve_i128_param(n, &shape, |v| v >= 0).map_err(named("n < 0"))?;
        let len: usize = shape.iter().product();
        let log_q = |p: f64| (1.0 - p).ln();
        if let Some(v) = self.generator.same_binomials(len, &ns, &ps, log_q) {
            return Array::from_vec(v, &shape);
        }
        let one = |i| self.legacy_binomial(ns.get(i) as i64, ps.get(i));
        Array::from_vec((0..len).map(one).collect::<Vec<_>>(), &shape)
    }

    /// Draws from the hypergeometric distribution, as `numpy.random.RandomState.hypergeometric`.
    pub fn hypergeometric(
        &mut self,
        ngood: IntParam<'_>,
        nbad: IntParam<'_>,
        nsample: IntParam<'_>,
        size: Option<&[usize]>,
    ) -> Result<Array> {
        let (shape, urns) = urns([ngood, nbad, nsample], size, true)?;
        let one = |[g, b, s]: [i64; 3]| self.legacy_hypergeometric(g, b, s);
        Array::from_vec(urns.into_iter().map(one).collect::<Vec<_>>(), &shape)
    }

    /// `multinomial(n, pvals, size)`: shape `[..size, len(pvals)]`.
    pub fn multinomial(&mut self, n: i64, pvals: &Array, size: Option<&[usize]>) -> Result<Array> {
        if pvals.ndim() != 1 {
            return value_error("pvals must be a 1-d sequence");
        }
        Cons::Unit.check(&pvals.into(), "pvals")?;
        let p = flat(pvals)?;
        check_pvals(&p, pvals.dtype())?;
        if n < 0 {
            return value_error("n < 0");
        }
        let (shape, rows) = rows_of(size, p.len())?;
        let mut out = vec![0i64; rows * p.len()];
        for row in out.chunks_exact_mut(p.len().max(1)) {
            let (last, head) = row.split_last_mut().expect("not empty");
            let (mut remaining_p, mut left) = (1.0, n);
            for (x, &p) in head.iter_mut().zip(&p) {
                *x = self.legacy_binomial(left, p / remaining_p);
                left = left.wrapping_sub(*x);
                if left <= 0 {
                    break;
                }
                remaining_p -= p;
            }
            if left > 0 {
                *last = left;
            }
        }
        Array::from_vec(out, &shape)
    }

    /// `dirichlet(alpha, size)`: shape `[..size, len(alpha)]`.
    pub fn dirichlet(&mut self, alpha: &Array, size: Option<&[usize]>) -> Result<Array> {
        if alpha.ndim() != 1 {
            return value_error("alpha must be a 1-d sequence");
        }
        let alpha = flat(alpha)?;
        if alpha.iter().any(|&a| a <= 0.0) {
            return value_error("alpha <= 0");
        }
        let (shape, rows) = rows_of(size, alpha.len())?;
        let mut out = Vec::with_capacity(rows * alpha.len());
        for _ in 0..rows {
            let row: Vec<f64> = alpha.iter().map(|&a| self.legacy_gamma(a)).collect();
            let inv = 1.0 / row.iter().fold(0.0, |acc, x| acc + x);
            out.extend(row.into_iter().map(|x| x * inv));
        }
        Array::from_vec(out, &shape)
    }

    /// `multivariate_normal(mean, cov, size, tol=tol)`: the draws, of shape `[..size, len(mean)]`,
    /// and whether `cov` is symmetric positive-semidefinite within `tol`. NumPy warns or raises
    /// when it is not, after the same draws.
    pub fn multivariate_normal(
        &mut self,
        mean: &Array,
        cov: &Array,
        size: Option<&[usize]>,
        tol: f64,
    ) -> Result<(Array, bool)> {
        let d = check_mean_cov(mean, cov)?;
        let (shape, _) = rows_of(size, d)?;
        let mut x = flat(&self.standard_normal(Some(&shape))?)?;
        let (mean, cov) = (flat(mean)?, cov.astype(DType::F64)?);
        let (_, s, vt) = crate::linalg::svd(&cov, true)?;
        let (cov, s, vt) = (flat(&cov)?, flat(&s)?, flat(&vt)?);
        let psd = (0..d * d).all(|ij| {
            let (i, j) = (ij / d, ij % d);
            let back: f64 = (0..d).map(|k| vt[k * d + i] * s[k] * vt[k * d + j]).sum();
            (back - cov[ij]).abs() <= tol + tol * cov[ij].abs()
        });
        let factor: Vec<f64> = (0..d * d).map(|kj| s[kj / d].sqrt() * vt[kj]).collect();
        for row in x.chunks_exact_mut(d.max(1)) {
            let z = row.to_vec();
            for (j, out) in row.iter_mut().enumerate() {
                // As NumPy's BLAS sums it: a product, then fused multiply-adds.
                let first = z[0] * factor[j];
                let dot = (1..d).fold(first, |acc, k| z[k].mul_add(factor[k * d + j], acc));
                *out = dot + mean[j];
            }
        }
        Ok((Array::from_vec(x, &shape)?, psd))
    }
}

/// The elements in C order, as `f64`.
fn flat(a: &Array) -> Result<Vec<f64>> {
    let vals = resolve_f64_param(Param::Array(a), a.shape(), |_| true)?;
    Ok((0..a.len()).map(|i| vals.get(i)).collect())
}

/// The output shape `[..size, k]` of a multivariate draw, and its number of rows.
fn rows_of(size: Option<&[usize]>, k: usize) -> Result<(Vec<usize>, usize)> {
    let mut shape = size.unwrap_or(&[]).to_vec();
    let rows = shape.iter().fold(1usize, |n, &d| n.saturating_mul(d));
    crate::memory::check(rows, k.max(1).saturating_mul(size_of::<f64>()))?;
    shape.push(k);
    Ok((shape, rows))
}

/// The checks of `choice` on `p`, for a population of `pop`.
fn check_weights(p: &Array, pop: usize) -> Result<Vec<f64>> {
    if p.ndim() != 1 {
        return value_error("'p' must be 1-dimensional");
    }
    if p.len() != pop {
        return value_error("'a' and 'p' must have same size");
    }
    let eps = match p.dtype() {
        DType::F16 => 2f64.powi(-10),
        DType::F32 => f32::EPSILON.into(),
        _ => f64::EPSILON,
    };
    let w = flat(p)?;
    let sum = kahan_sum(&w);
    if sum.is_nan() {
        return value_error("probabilities contain NaN");
    }
    if w.iter().any(|&w| w < 0.0) {
        return value_error("probabilities are not non-negative");
    }
    if (sum - 1.0).abs() > eps.sqrt() {
        return value_error("probabilities do not sum to 1");
    }
    Ok(w)
}
