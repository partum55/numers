//! Pure Rust 1-D and N-D Fast Fourier Transforms, frequency grids, and shifts.
//!
//! Lengths whose prime factors are small go through a mixed-radix Stockham FFT (radix 8, 4, 2, 3,
//! 5 and a direct butterfly for other primes up to 64); other lengths through Bluestein's chirp-z
//! algorithm on such a length. Both are `O(N log N)`. Plans are made once per length.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

use crate::kernels::complex::{Complex, ComplexFloat};
use crate::kernels::{par, walk};

/// Normalization mode matching NumPy's `norm` parameter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Norm {
    /// No scaling on forward transform, `1 / n` on inverse.
    #[default]
    Backward,
    /// `1 / sqrt(n)` on both forward and inverse transforms.
    Ortho,
    /// `1 / n` on forward transform, no scaling on inverse.
    Forward,
}

impl Norm {
    /// The scaling of the transform in the other direction.
    #[inline]
    pub const fn swap(self) -> Self {
        match self {
            Norm::Backward => Norm::Forward,
            Norm::Ortho => Norm::Ortho,
            Norm::Forward => Norm::Backward,
        }
    }

    #[inline]
    pub(crate) fn scale<T: ComplexFloat>(self, n: usize, inverse: bool) -> T {
        let eff = if inverse { self.swap() } else { self };
        match eff {
            Norm::Backward => T::ONE,
            Norm::Ortho => T::from_f64_val(1.0 / (n as f64).sqrt()),
            Norm::Forward => T::from_f64_val(1.0 / (n as f64)),
        }
    }
}

/// Largest prime factor transformed directly, in `O(p)` per element; lengths with a larger one go
/// through Bluestein's algorithm.
const DIRECT_PRIME: usize = 64;

/// Length of a stage from which its butterflies are shared among threads.
const PAR_LEN: usize = 1 << 15;

/// One pass of a Stockham autosort FFT: the `m * r` elements of each of `s` interleaved
/// sequences (element `j` of sequence `q` at `q + s * j`) go through radix-`r` butterflies, and
/// come out as `r` sequences of `m` each, interleaved in `s * r`.
struct Stage<T> {
    r: usize,
    m: usize,
    s: usize,
    /// `w^(p * k)` at `(k - 1) * m + p` for `p < m` and `1 <= k < r`, `w` the `m * r`-th root of unity.
    twiddles: Vec<Complex<T>>,
    /// The `r`-th roots of unity, for a radix without its own butterfly.
    roots: Vec<Complex<T>>,
}

enum PlanKind<T> {
    One,
    Stockham(Vec<Stage<T>>),
    Bluestein {
        m: usize,
        chirp: Vec<Complex<T>>,
        /// The transform of the conjugate chirp, scaled by `1 / m`.
        b_fft: Vec<Complex<T>>,
        inner: Arc<Plan1d<T>>,
    },
}

/// A complex FFT of one length and direction, made once and kept (see [`Plan1d::get`]).
pub(crate) struct Plan1d<T> {
    n: usize,
    inverse: bool,
    kind: PlanKind<T>,
}

/// `exp(sign * 2 pi i * k / n)`. The angle is taken from the nearest quarter turn, by integers: at
/// most `pi / 4` is left, so its rounding does not reach the last digit of the root.
fn root<T: ComplexFloat>(k: usize, n: usize, sign: f64) -> Complex<T> {
    let (k4, n) = (4 * (k % n) as i128, n as i128);
    let quarter = (2 * k4 + n) / (2 * n);
    let rest = (k4 - quarter * n) as f64 / n as f64;
    let (c, s) = T::cos_sin_f64(rest * (PI / 2.0));
    let (c, s) = match quarter % 4 {
        0 => (c, s),
        1 => (-s, c),
        2 => (-c, -s),
        _ => (s, -c),
    };
    Complex::new(c, if sign < 0.0 { -s } else { s })
}

/// `n` as radices, powers of two first. `None` if `n` has a prime factor beyond [`DIRECT_PRIME`].
/// Eights are the fastest where a vector holds at most eight numbers (`eights`), else fours.
fn radices(n: usize, eights: bool) -> Option<Vec<usize>> {
    let twos = n.trailing_zeros() as usize;
    let mut n = n >> twos;
    let (r8, r4, r2) = match (eights, twos) {
        (_, 1) => (0, 0, 1),
        (true, _) if twos % 3 == 1 => (twos / 3 - 1, 2, 0),
        (true, _) => (twos / 3, twos % 3 / 2, 0),
        (false, _) if twos % 2 == 1 => (1, (twos - 3) / 2, 0),
        (false, _) => (0, twos / 2, 0),
    };
    let mut out = [vec![8; r8], vec![4; r4], vec![2; r2]].concat();
    let mut p = 3;
    while n > 1 {
        if p > DIRECT_PRIME {
            return None;
        }
        while n.is_multiple_of(p) {
            out.push(p);
            n /= p;
        }
        p += 2;
    }
    Some(out)
}

/// The smallest number of the form `2^a 3^b 5^c` from `n` up: a length with fast transforms.
fn smooth_from(n: usize) -> usize {
    let mut best = n.next_power_of_two();
    let mut p5 = 1;
    while p5 < best {
        let mut p35 = p5;
        while p35 < best {
            let mut v = p35;
            while v < n {
                v *= 2;
            }
            best = best.min(v);
            p35 *= 3;
        }
        p5 *= 5;
    }
    best
}

/// The plans made so far, by element type, kind, length and direction. NumPy (pocketfft) keeps
/// its plans too; a plan costs about as much to make as one transform.
fn cached<P: Send + Sync + 'static>(n: usize, inverse: bool, make: impl FnOnce() -> P) -> Arc<P> {
    type Cache = HashMap<(TypeId, usize, bool), Arc<dyn Any + Send + Sync>>;
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    let key = (TypeId::of::<P>(), n, inverse);
    let cache = CACHE.get_or_init(Default::default);
    if let Some(p) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Arc::clone(p).downcast().expect("keyed by type");
    }
    let plan = Arc::new(make());
    let mut cache = cache.lock().unwrap_or_else(|e| e.into_inner());
    // Plans of many lengths are not kept forever: memory over speed.
    if cache.len() >= 64 {
        cache.clear();
    }
    cache.insert(key, plan.clone());
    plan
}

/// `-i * z`.
#[inline(always)]
fn turned<T: ComplexFloat>(z: Complex<T>) -> Complex<T> {
    Complex::new(z.im, -z.re)
}

#[inline(always)]
fn butterfly4<T: ComplexFloat>(a: [Complex<T>; 4]) -> [Complex<T>; 4] {
    let (t0, t1) = (a[0] + a[2], a[0] - a[2]);
    let (t2, t3) = (a[1] + a[3], turned(a[1] - a[3]));
    [t0 + t2, t1 + t3, t0 - t2, t1 - t3]
}

/// The forward transform of `R` numbers, for the radices 2, 3, 4, 5 and 8.
#[inline(always)]
fn butterfly<T: ComplexFloat, const R: usize>(a: [Complex<T>; R]) -> [Complex<T>; R] {
    let mut o = a;
    match R {
        2 => (o[0], o[1]) = (a[0] + a[1], a[0] - a[1]),
        3 => {
            let h = T::from_f64_val(0.75f64.sqrt());
            let t1 = a[1] + a[2];
            let t2 = a[0] - t1 * T::HALF;
            let t3 = turned(a[1] - a[2]) * h;
            (o[0], o[1], o[2]) = (a[0] + t1, t2 + t3, t2 - t3);
        }
        4 => [o[0], o[1], o[2], o[3]] = butterfly4([a[0], a[1], a[2], a[3]]),
        5 => {
            let c1 = T::from_f64_val((0.4 * PI).cos());
            let c2 = T::from_f64_val((0.8 * PI).cos());
            let s1 = T::from_f64_val((0.4 * PI).sin());
            let s2 = T::from_f64_val((0.8 * PI).sin());
            let (t1, t2, t3, t4) = (a[1] + a[4], a[2] + a[3], a[1] - a[4], a[2] - a[3]);
            let m1 = a[0] + t1 * c1 + t2 * c2;
            let m2 = a[0] + t1 * c2 + t2 * c1;
            let n1 = turned(t3 * s1 + t4 * s2);
            let n2 = turned(t3 * s2 - t4 * s1);
            o[0] = a[0] + t1 + t2;
            (o[1], o[4]) = (m1 + n1, m1 - n1);
            (o[2], o[3]) = (m2 + n2, m2 - n2);
        }
        8 => {
            let h = T::from_f64_val(0.5f64.sqrt());
            let e = butterfly4([a[0], a[2], a[4], a[6]]);
            let u = butterfly4([a[1], a[3], a[5], a[7]]);
            let u = [
                u[0],
                (u[1] + turned(u[1])) * h,
                turned(u[2]),
                (turned(u[3]) - u[3]) * h,
            ];
            for k in 0..4 {
                (o[k], o[k + 4]) = (e[k] + u[k], e[k] - u[k]);
            }
        }
        _ => unreachable!("a radix without a butterfly"),
    }
    o
}

/// The place of output `j` of a forward butterfly of radix `r`: the inverse one has the same
/// outputs in the order `0, r - 1, ..., 1`.
#[inline(always)]
fn place(j: usize, r: usize, inverse: bool) -> usize {
    if inverse && j > 0 { r - j } else { j }
}

/// `R` runs of `W` elements of `x`, `step` apart.
///
/// Here and below there are loops and `inline(always)` closures only: `array::from_fn`,
/// `copy_from_slice` and plain closures are not always inlined into functions with target features,
/// and such a call costs more than a butterfly.
#[inline(always)]
fn runs<T, const R: usize, const W: usize>(
    x: &[Complex<T>],
    at: usize,
    step: usize,
) -> [&[Complex<T>; W]; R] {
    let mut out = [x[at..].first_chunk().expect("inside the stage"); R];
    for (j, o) in out.iter_mut().enumerate().skip(1) {
        *o = x[at + j * step..].first_chunk().expect("inside the stage");
    }
    out
}

/// `W` butterflies at once: the elements `i` of the runs `a`, times `w(j, i)` when they come out.
/// Real and imaginary parts go to arrays of their own, which is what makes compilers use vectors.
#[inline(always)]
fn butterflies<T: ComplexFloat, const R: usize, const W: usize>(
    a: [&[Complex<T>; W]; R],
    w: impl Fn(usize, usize) -> Complex<T>,
) -> ([[T; W]; R], [[T; W]; R]) {
    let (mut re, mut im) = ([[T::ZERO; W]; R], [[T::ZERO; W]; R]);
    for i in 0..W {
        let mut o = [Complex::zero(); R];
        for j in 0..R {
            o[j] = a[j][i];
        }
        let o = butterfly::<T, R>(o);
        for j in 0..R {
            let z = if j == 0 { o[0] } else { o[j] * w(j, i) };
            (re[j][i], im[j][i]) = (z.re, z.im);
        }
    }
    (re, im)
}

/// The butterflies of `p` for the sequences `q .. q + W` of [`Stage`].
#[inline(always)]
fn across<T: ComplexFloat, const R: usize, const W: usize>(
    st: &Stage<T>,
    x: &[Complex<T>],
    out: &mut [Complex<T>],
    p: usize,
    q: usize,
    inverse: bool,
) {
    let a = runs::<T, R, W>(x, q + st.s * p, st.s * st.m);
    let mut w = [Complex::zero(); R];
    for (j, w) in w.iter_mut().enumerate().skip(1) {
        *w = st.twiddles[(place(j, R, inverse) - 1) * st.m + p];
    }
    let (re, im) = butterflies(
        a,
        #[inline(always)]
        |j, _| w[j],
    );
    for j in 0..R {
        let at = q + place(j, R, inverse) * st.s;
        let y: &mut [Complex<T>; W] = out[at..].first_chunk_mut().expect("inside the stage");
        for i in 0..W {
            y[i] = Complex::new(re[j][i], im[j][i]);
        }
    }
}

/// The butterflies `p .. p + W` of the first stage, which has one sequence.
#[inline(always)]
fn along<T: ComplexFloat, const R: usize, const W: usize>(
    st: &Stage<T>,
    x: &[Complex<T>],
    out: &mut [Complex<T>],
    p: usize,
    inverse: bool,
) {
    let a = runs::<T, R, W>(x, p, st.m);
    // Output 0 has no factor; any run stands in for it.
    let mut w = runs::<T, R, W>(&st.twiddles, p, 0);
    for (j, w) in w.iter_mut().enumerate().skip(1) {
        let k = place(j, R, inverse) - 1;
        *w = st.twiddles[k * st.m + p..]
            .first_chunk()
            .expect("inside the stage");
    }
    let (re, im) = butterflies(
        a,
        #[inline(always)]
        |j, i| w[j][i],
    );
    let mut o = [[Complex::zero(); W]; R];
    for j in 0..R {
        let o = &mut o[place(j, R, inverse)];
        for i in 0..W {
            o[i] = Complex::new(re[j][i], im[j][i]);
        }
    }
    for (i, y) in out.as_chunks_mut::<R>().0.iter_mut().enumerate() {
        for k in 0..R {
            y[k] = o[k][i];
        }
    }
}

/// [`stage_part`] for a radix with a butterfly.
#[inline(always)]
fn stage_of<T: ComplexFloat, const R: usize>(
    st: &Stage<T>,
    x: &[Complex<T>],
    y: &mut [Complex<T>],
    p0: usize,
    inverse: bool,
) {
    let s = st.s;
    if s == 1 {
        let (n, mut i) = (y.len() / R, 0);
        while i < n {
            let w = if n - i >= 32 {
                32
            } else if n - i >= 8 {
                8
            } else {
                1
            };
            let out = &mut y[i * R..(i + w) * R];
            match w {
                32 => along::<T, R, 32>(st, x, out, p0 + i, inverse),
                8 => along::<T, R, 8>(st, x, out, p0 + i, inverse),
                _ => along::<T, R, 1>(st, x, out, p0 + i, inverse),
            }
            i += w;
        }
        return;
    }
    for (dp, out) in y.chunks_exact_mut(s * R).enumerate() {
        let (p, mut q) = (p0 + dp, 0);
        while q + 32 <= s {
            across::<T, R, 32>(st, x, out, p, q, inverse);
            q += 32;
        }
        while q + 8 <= s {
            across::<T, R, 8>(st, x, out, p, q, inverse);
            q += 8;
        }
        if q + 4 <= s {
            across::<T, R, 4>(st, x, out, p, q, inverse);
            q += 4;
        }
        while q < s {
            across::<T, R, 1>(st, x, out, p, q, inverse);
            q += 1;
        }
    }
}

/// Radix-`r` butterflies of [`Stage`], on the `p` from `p0` whose outputs are `y`.
#[inline(always)]
fn stage_part<T: ComplexFloat>(
    st: &Stage<T>,
    x: &[Complex<T>],
    y: &mut [Complex<T>],
    p0: usize,
    inverse: bool,
) {
    match st.r {
        2 => stage_of::<T, 2>(st, x, y, p0, inverse),
        3 => stage_of::<T, 3>(st, x, y, p0, inverse),
        4 => stage_of::<T, 4>(st, x, y, p0, inverse),
        5 => stage_of::<T, 5>(st, x, y, p0, inverse),
        8 => stage_of::<T, 8>(st, x, y, p0, inverse),
        _ => stage_prime(st, x, y, p0),
    }
}

/// [`stage_part`] for any odd prime. The terms of `j` and `r - j` have conjugate roots, so their sum
/// takes the cosine and their difference the sine: half the products, and less rounding.
#[inline(always)]
fn stage_prime<T: ComplexFloat>(st: &Stage<T>, x: &[Complex<T>], y: &mut [Complex<T>], p0: usize) {
    let (r, m, s) = (st.r, st.m, st.s);
    let half = r / 2;
    let mut a = [Complex::zero(); DIRECT_PRIME];
    for (dp, out) in y.chunks_exact_mut(s * r).enumerate() {
        let p = p0 + dp;
        let at = |j: usize, q: usize| q + s * (p + j * m);
        let w = |k: usize| st.twiddles[(k - 1) * m + p];
        for q in 0..s {
            let a0 = x[at(0, q)];
            let mut total = a0;
            for j in 1..=half {
                let (u, v) = (x[at(j, q)], x[at(r - j, q)]);
                a[j] = u + v;
                a[half + j] = u - v;
                total += a[j];
            }
            out[q] = total;
            for k in 1..=half {
                let (mut even, mut odd) = (a0, Complex::zero());
                for j in 1..=half {
                    let root = st.roots[(j * k) % r];
                    even += a[j] * root.re;
                    odd += a[half + j] * root.im;
                }
                let odd = Complex::new(-odd.im, odd.re);
                out[q + k * s] = (even + odd) * w(k);
                out[q + (r - k) * s] = (even - odd) * w(r - k);
            }
        }
    }
}

impl<T: ComplexFloat + 'static> Plan1d<T> {
    /// The plan for length `n` in that direction, made on first use.
    pub(crate) fn get(n: usize, inverse: bool) -> Arc<Self> {
        cached(n, inverse, || Self::new(n, inverse))
    }

    fn new(n: usize, inverse: bool) -> Self {
        let sign = if inverse { 1.0 } else { -1.0 };
        let kind = if n <= 1 {
            PlanKind::One
        } else if let Some(rs) = radices(n, size_of::<T>() == 8) {
            let mut stages = Vec::with_capacity(rs.len());
            let (mut len, mut s) = (n, 1);
            for r in rs {
                let m = len / r;
                let mut twiddles = Vec::with_capacity(m * (r - 1));
                for k in 1..r {
                    twiddles.extend((0..m).map(|p| root(p * k, len, sign)));
                }
                let roots = if r > 5 && r != 8 {
                    (0..r).map(|k| root(k, r, sign)).collect()
                } else {
                    Vec::new()
                };
                stages.push(Stage {
                    r,
                    m,
                    s,
                    twiddles,
                    roots,
                });
                len = m;
                s *= r;
            }
            PlanKind::Stockham(stages)
        } else {
            // X_k = c_k * sum_j (x_j c_j) conj(c_{k-j}) with c_j = exp(sign pi i j^2 / n): a
            // convolution, done by FFTs of a length with small factors.
            // Powers of two are the fastest factors.
            let m = 16 * smooth_from((2 * n - 1).div_ceil(16));
            let two_n = (2 * n) as u128;
            let chirp: Vec<Complex<T>> = (0..n)
                .map(|k| root(((k as u128 * k as u128) % two_n) as usize, 2 * n, sign))
                .collect();
            let inner = Self::get(m, false);
            let mut b_fft = vec![Complex::zero(); m];
            b_fft[0] = chirp[0].conj();
            for k in 1..n {
                b_fft[k] = chirp[k].conj();
                b_fft[m - k] = chirp[k].conj();
            }
            let mut scratch = vec![Complex::zero(); inner.scratch_len()];
            inner.execute(&mut b_fft, &mut scratch, T::from_f64_val(1.0 / m as f64));
            PlanKind::Bluestein {
                m,
                chirp,
                b_fft,
                inner,
            }
        };
        Self { n, inverse, kind }
    }

    /// Length of the scratch that [`Plan1d::execute`] needs.
    #[inline]
    pub(crate) fn scratch_len(&self) -> usize {
        match &self.kind {
            PlanKind::One => 0,
            PlanKind::Stockham(_) => self.n,
            PlanKind::Bluestein { m, inner, .. } => m + inner.scratch_len(),
        }
    }

    /// The transform of `buf` (of the plan's length), times `scale`, in place.
    pub(crate) fn execute(&self, buf: &mut [Complex<T>], scratch: &mut [Complex<T>], scale: T) {
        match &self.kind {
            PlanKind::One => {
                if self.n == 1 {
                    buf[0] = buf[0] * scale;
                }
            }
            PlanKind::Stockham(stages) => {
                let inverse = self.inverse;
                let (mut x, mut y) = (&mut buf[..self.n], &mut scratch[..self.n]);
                for st in stages {
                    let unit = st.s * st.r;
                    let xs: &[Complex<T>] = x;
                    par::chunks(
                        y,
                        unit,
                        (PAR_LEN / unit).max(1),
                        self.n >= PAR_LEN,
                        |from, part| {
                            walk::simd(
                                #[inline(always)]
                                || stage_part(st, xs, part, from, inverse),
                            )
                        },
                    );
                    std::mem::swap(&mut x, &mut y);
                }
                // After an odd number of stages the result is in the scratch.
                if stages.len() % 2 == 1 {
                    buf[..self.n].copy_from_slice(&scratch[..self.n]);
                }
                if scale != T::ONE {
                    for z in &mut buf[..self.n] {
                        *z = *z * scale;
                    }
                }
            }
            PlanKind::Bluestein {
                m,
                chirp,
                b_fft,
                inner,
            } => {
                let (a, rest) = scratch.split_at_mut(*m);
                for ((d, &x), &c) in a.iter_mut().zip(&buf[..self.n]).zip(chirp) {
                    *d = x * c;
                }
                a[self.n..].fill(Complex::zero());
                inner.execute(a, rest, T::ONE);
                // The inverse transform as the conjugate of the forward one of the conjugate.
                for (z, &b) in a.iter_mut().zip(b_fft) {
                    *z = (*z * b).conj();
                }
                inner.execute(a, rest, T::ONE);
                for ((d, &z), &c) in buf[..self.n].iter_mut().zip(a.iter()).zip(chirp) {
                    *d = z.conj() * c * scale;
                }
            }
        }
    }
}

pub(crate) struct RfftPlan<T> {
    n: usize,
    pub(crate) inner: Arc<Plan1d<T>>,
    unpack_twiddles: Vec<Complex<T>>,
}

impl<T: ComplexFloat + 'static> RfftPlan<T> {
    /// The plan for real input of length `n`, made on first use.
    pub(crate) fn get(n: usize) -> Arc<Self> {
        cached(n, false, || Self::new(n))
    }

    fn new(n: usize) -> Self {
        if n > 1 && n.is_multiple_of(2) {
            let m = n / 2;
            let inner = Plan1d::get(m, false);
            let unpack_twiddles = (1..m).map(|k| root(k, n, -1.0)).collect();
            Self {
                n,
                inner,
                unpack_twiddles,
            }
        } else {
            Self {
                n,
                inner: Plan1d::get(n, false),
                unpack_twiddles: Vec::new(),
            }
        }
    }

    /// The half `X_0 ..= X_{n/2}` of `real_in`, which has zeros after its end if shorter than `n`.
    pub(crate) fn execute_into(
        &self,
        real_in: &[T],
        complex_out: &mut [Complex<T>],
        buf: &mut [Complex<T>],
        scratch: &mut [Complex<T>],
        scale: T,
        conj_out: bool,
    ) {
        if self.n == 1 {
            let x = real_in.first().map_or(T::ZERO, |&x| x);
            complex_out[0] = Complex::new(x * scale, T::ZERO);
            return;
        }
        if self.n.is_multiple_of(2) {
            let m = self.n / 2;
            let z = &mut buf[..m];
            let (pairs, last) = real_in.as_chunks::<2>();
            for (z, &[re, im]) in z.iter_mut().zip(pairs) {
                *z = Complex::new(re, im);
            }
            z[pairs.len()..].fill(Complex::zero());
            if let &[re] = last {
                z[pairs.len()].re = re;
            }
            self.inner.execute(z, scratch, T::ONE);
            let z0 = z[0];
            complex_out[0] = Complex::new((z0.re + z0.im) * scale, T::ZERO);
            complex_out[m] = Complex::new((z0.re - z0.im) * scale, T::ZERO);
            for k in 1..m {
                let zk = z[k];
                let zmk_conj = z[m - k].conj();
                let even = Complex::new(
                    (zk.re + zmk_conj.re) * T::HALF,
                    (zk.im + zmk_conj.im) * T::HALF,
                );
                let diff = zk - zmk_conj;
                let odd_term = Complex::new(diff.im * T::HALF, -diff.re * T::HALF);
                let val = (even + self.unpack_twiddles[k - 1] * odd_term) * scale;
                complex_out[k] = if conj_out { val.conj() } else { val };
            }
        } else {
            let z = &mut buf[..self.n];
            for (z, &re) in z.iter_mut().zip(real_in) {
                *z = Complex::new(re, T::ZERO);
            }
            z[real_in.len()..].fill(Complex::zero());
            self.inner.execute(z, scratch, scale);
            let out_len = self.n / 2 + 1;
            if conj_out {
                for (dst, &src) in complex_out[..out_len].iter_mut().zip(&z[..out_len]) {
                    *dst = src.conj();
                }
            } else {
                complex_out[..out_len].copy_from_slice(&z[..out_len]);
            }
        }
    }
}

/// The inverse of [`RfftPlan`]: real output of length `n` from its `n / 2 + 1` Hermitian half,
/// by a complex transform of half the length when `n` is even.
pub(crate) struct IrfftPlan<T> {
    n: usize,
    pub(crate) inner: Arc<Plan1d<T>>,
    /// `exp(2 pi i k / n)` for `k < n / 2`.
    twiddles: Vec<Complex<T>>,
}

impl<T: ComplexFloat + 'static> IrfftPlan<T> {
    /// The plan for real output of length `n`, made on first use.
    pub(crate) fn get(n: usize) -> Arc<Self> {
        cached(n, true, || Self::new(n))
    }

    fn new(n: usize) -> Self {
        if n > 1 && n.is_multiple_of(2) {
            Self {
                n,
                inner: Plan1d::get(n / 2, true),
                twiddles: (0..n / 2).map(|k| root(k, n, 1.0)).collect(),
            }
        } else {
            Self {
                n,
                inner: Plan1d::get(n, true),
                twiddles: Vec::new(),
            }
        }
    }

    /// Whether the input is the half `X_0 ..= X_{n/2}` (else the whole Hermitian spectrum).
    pub(crate) fn takes_half(&self) -> bool {
        !self.twiddles.is_empty()
    }

    /// Length of the input buffer of [`IrfftPlan::execute`].
    pub(crate) fn buf_len(&self) -> usize {
        if self.takes_half() {
            self.n / 2 + 1
        } else {
            self.n
        }
    }

    /// The real signal of the spectrum in `buf` (overwritten), times `scale`, into `out`.
    pub(crate) fn execute(
        &self,
        buf: &mut [Complex<T>],
        out: &mut [T],
        scratch: &mut [Complex<T>],
        scale: T,
    ) {
        if !self.takes_half() {
            self.inner.execute(&mut buf[..self.n], scratch, scale);
            for (d, z) in out.iter_mut().zip(buf.iter()) {
                *d = z.re;
            }
            return;
        }
        // x_{2j} + i x_{2j+1} = sum_k (E_k + i O_k) exp(2 pi i k j / m) * 2 / n, with
        // E_k = (X_k + conj X_{m-k}) / 2 and O_k = (X_k - conj X_{m-k}) / 2 * exp(2 pi i k / n).
        let m = self.n / 2;
        let z = |xk: Complex<T>, xmk: Complex<T>, w: Complex<T>| {
            let e = (xk + xmk.conj()) * T::HALF;
            let o = (xk - xmk.conj()) * T::HALF * w;
            e + Complex::new(-o.im, o.re)
        };
        let (x0, xm) = (buf[0], buf[m]);
        buf[0] = z(x0, xm, self.twiddles[0]);
        for k in 1..=m / 2 {
            let (xk, xmk) = (buf[k], buf[m - k]);
            buf[k] = z(xk, xmk, self.twiddles[k]);
            buf[m - k] = z(xmk, xk, self.twiddles[m - k]);
        }
        self.inner.execute(&mut buf[..m], scratch, scale + scale);
        for (pair, v) in out.as_chunks_mut::<2>().0.iter_mut().zip(&buf[..m]) {
            pair[0] = v.re;
            pair[1] = v.im;
        }
    }
}

#[inline]
pub(crate) fn fill_hermitian_buf<T: ComplexFloat>(
    buf: &mut [Complex<T>],
    n: usize,
    in_len: usize,
    conj_in: bool,
    mut read: impl FnMut(usize) -> Complex<T>,
) {
    if n == 1 {
        buf[0] = Complex::new(read(0).re, T::ZERO);
        return;
    }
    let half = n / 2;
    let copy_len = in_len.min(half + 1);
    for slot in &mut buf[..n] {
        *slot = Complex::zero();
    }
    buf[0] = Complex::new(read(0).re, T::ZERO);
    for k in 1..copy_len {
        let mut v = read(k);
        if conj_in {
            v = v.conj();
        }
        if n.is_multiple_of(2) && k == half {
            buf[half] = Complex::new(v.re, T::ZERO);
        } else {
            buf[k] = v;
            buf[n - k] = v.conj();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dft(x: &[Complex<f64>], inverse: bool) -> Vec<Complex<f64>> {
        let n = x.len();
        let sign = if inverse { 1.0 } else { -1.0 };
        (0..n)
            .map(|k| {
                x.iter().enumerate().fold(Complex::zero(), |acc, (j, &v)| {
                    acc + v * root(j * k, n, sign)
                })
            })
            .collect()
    }

    #[test]
    fn matches_the_definition() {
        // Powers of two, small primes, a direct prime (61), Bluestein (67, 2 * 101).
        for n in [
            1, 2, 3, 4, 5, 6, 7, 8, 12, 15, 16, 30, 49, 61, 64, 67, 100, 128, 202, 243, 1000, 1024,
            2048,
        ] {
            let x: Vec<Complex<f64>> = (0..n)
                .map(|j| Complex::new((j as f64 * 0.37).sin(), (j as f64 * 0.11).cos()))
                .collect();
            for inverse in [false, true] {
                let plan = Plan1d::<f64>::get(n, inverse);
                let mut buf = x.clone();
                let mut scratch = vec![Complex::zero(); plan.scratch_len()];
                plan.execute(&mut buf, &mut scratch, 1.0);
                let want = dft(&x, inverse);
                let scale = want
                    .iter()
                    .map(|z| z.re.abs() + z.im.abs())
                    .fold(1.0, f64::max);
                for (g, w) in buf.iter().zip(&want) {
                    let err = (g.re - w.re).abs() + (g.im - w.im).abs();
                    assert!(
                        err < 1e-12 * scale * (n as f64),
                        "n {n} inverse {inverse}: {err}"
                    );
                }
            }
        }
        for n in [1, 2, 4, 10, 15, 64, 202, 1000] {
            let x: Vec<f64> = (0..n).map(|j| (j as f64 * 0.73).sin() + 0.1).collect();
            let full = dft(
                &x.iter().map(|&v| Complex::new(v, 0.0)).collect::<Vec<_>>(),
                false,
            );
            let plan = IrfftPlan::<f64>::get(n);
            let mut buf = full[..plan.buf_len()].to_vec();
            let mut out = vec![0.0; n];
            let mut scratch = vec![Complex::zero(); plan.inner.scratch_len()];
            plan.execute(&mut buf, &mut out, &mut scratch, 1.0 / n as f64);
            for (g, w) in out.iter().zip(&x) {
                assert!((g - w).abs() < 1e-12, "irfft n {n}: {g} {w}");
            }
        }
        for n in 1..3000 {
            for eights in [false, true] {
                if let Some(rs) = radices(n, eights) {
                    assert_eq!(rs.iter().product::<usize>(), n);
                }
            }
        }
        assert_eq!(radices(48, true), Some(vec![4, 4, 3]));
        assert_eq!(radices(512, true), Some(vec![8, 8, 8]));
        assert_eq!(radices(512, false), Some(vec![8, 4, 4, 4]));
        assert_eq!(radices(67, true), None);
        assert_eq!(smooth_from(2 * 67 - 1), 135);
    }
}
