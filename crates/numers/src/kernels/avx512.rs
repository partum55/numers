//! Whole-vector versions of some float functions, written with AVX-512 instructions: table lookups
//! with `vpermi2pd`, exponents with `vscalefpd`, `vgetexppd` and `vgetmantpd`. They are what the
//! vector math of [`crate::kernels::math`] cannot be in portable code, which has no lookups and no
//! instruction to scale by a power of two, and they stay within 1 ULP like it.
//!
//! Each kernel takes a run of contiguous elements, reads every input before it writes the output
//! of the same vector, and so may write over its input. [`block`] gives the kernel of a function
//! when the processor has AVX-512 (see [`crate::kernels::walk::level`]); the loops use the portable
//! functions otherwise, and for strided elements.

/// The functions with a kernel here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Exp,
    Exp2,
    Log,
    Log2,
    Log10,
    Sinh,
    Cosh,
    Expm1,
    Log1p,
    Tanh,
    Arcsinh,
    Arccosh,
    Arctanh,
    Arcsin,
    Arccos,
    Arctan,
    Cbrt,
    Tan,
}

/// A kernel: `out[i] = f(a[i])` for `i < n`. `out` may be `a`.
pub type Block<A, O = A> = unsafe fn(*const A, *mut O, usize);

/// The element types with kernels.
pub trait Blocks: Sized {
    /// The kernel of `op` for this type, if there is one and the processor can run it.
    fn block(op: Op) -> Option<Block<Self>>;
}

impl Blocks for f32 {
    #[inline]
    fn block(op: Op) -> Option<Block<f32>> {
        #[cfg(target_arch = "x86_64")]
        if crate::kernels::walk::level() == crate::kernels::walk::Level::Avx512 {
            return Some(match op {
                Op::Cbrt => x86::cbrt_f32,
                Op::Arctan => x86::arctan_f32,
                Op::Arcsin => x86::arcsin_f32,
                Op::Arccos => x86::arccos_f32,
                Op::Arcsinh => x86::arcsinh_f32,
                Op::Arccosh => x86::arccosh_f32,
                Op::Arctanh => x86::arctanh_f32,
                Op::Exp2 => x86::exp2_f32,
                Op::Log2 => x86::log2_f32,
                Op::Log10 => x86::log10_f32,
                Op::Sinh => x86::sinh_f32,
                Op::Cosh => x86::cosh_f32,
                Op::Expm1 => x86::expm1_f32,
                Op::Log1p => x86::log1p_f32,
                // The portable ones of `f32` vectorize, and are faster.
                Op::Exp | Op::Log | Op::Tanh | Op::Tan => return None,
            });
        }
        let _ = op;
        None
    }
}

impl Blocks for f64 {
    #[inline]
    fn block(op: Op) -> Option<Block<f64>> {
        #[cfg(target_arch = "x86_64")]
        if crate::kernels::walk::level() == crate::kernels::walk::Level::Avx512 {
            return Some(match op {
                Op::Cbrt => x86::cbrt_f64,
                Op::Tan => x86::tan_f64,
                Op::Arctan => x86::arctan_f64,
                Op::Arcsin => x86::arcsin_f64,
                Op::Arccos => x86::arccos_f64,
                Op::Tanh => x86::tanh_f64,
                Op::Arcsinh => x86::arcsinh_f64,
                Op::Arccosh => x86::arccosh_f64,
                Op::Arctanh => x86::arctanh_f64,
                Op::Exp => x86::exp_f64,
                Op::Exp2 => x86::exp2_f64,
                Op::Log => x86::log_f64,
                Op::Log2 => x86::log2_f64,
                Op::Log10 => x86::log10_f64,
                Op::Sinh => x86::sinh_f64,
                Op::Cosh => x86::cosh_f64,
                Op::Expm1 => x86::expm1_f64,
                Op::Log1p => x86::log1p_f64,
            });
        }
        let _ = op;
        None
    }
}

/// A kernel of two inputs: `out[i] = f(a[i * sa], b[i * sb])` for `i < n`, where `sa` and `sb`
/// are 0 or 1. `out` may be `a` or `b`.
pub type Pair<A, B = A, O = A> = unsafe fn(*const A, usize, *const B, usize, *mut O, usize);

/// The kernel of `power` for `T`, if there is one and the processor can run it.
#[inline]
pub fn power_block<T: 'static>() -> Option<Pair<T>> {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::walk::level() == crate::kernels::walk::Level::Avx512 {
        let pair: [&dyn std::any::Any; 2] =
            [&(x86::pow_f64 as Pair<f64>), &(x86::pow_f32 as Pair<f32>)];
        return pair
            .iter()
            .find_map(|f| f.downcast_ref::<Pair<T>>().copied());
    }
    None
}

/// The kernel of `arctan2` for `T`, if there is one and the processor can run it.
#[inline]
pub fn arctan2_block<T: 'static>() -> Option<Pair<T>> {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::walk::level() == crate::kernels::walk::Level::Avx512 {
        let pair: [&dyn std::any::Any; 2] = [
            &(x86::arctan2_f64 as Pair<f64>),
            &(x86::arctan2_f32 as Pair<f32>),
        ];
        return pair
            .iter()
            .find_map(|f| f.downcast_ref::<Pair<T>>().copied());
    }
    None
}

/// Whether [`power_block`] takes a shortcut for the exponent `y` when it is one value for all:
/// NumPy's, `x * x` and the like.
#[inline]
pub fn power_shortcut<T: 'static + Copy>(y: T) -> bool {
    if std::any::TypeId::of::<T>() != std::any::TypeId::of::<f64>() {
        return false;
    }
    // SAFETY: `T` is `f64`.
    let y = unsafe { std::mem::transmute_copy::<T, f64>(&y) };
    [2.0, 1.0, -1.0, 0.5].contains(&y)
}

/// `sum(a[i] * b[i])` for `i < n` as [`crate::kernels::reduce`]'s `dot_piece` sums it, in 32
/// lanes of partial sums, products then sums (no fused multiply-add), the lanes added pairwise
/// and the rest one by one: the same result, bit for bit, in whole AVX-512 vectors. `None`
/// without AVX-512.
///
/// # Safety
/// `n` elements are valid at `a` and `b`.
#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn dot_f64(a: *const f64, b: *const f64, n: usize) -> Option<f64> {
    if crate::kernels::walk::level() != crate::kernels::walk::Level::Avx512 {
        return None;
    }
    // SAFETY: the processor has AVX-512; the caller's promise.
    Some(unsafe { x86::dot_f64(a, b, n) })
}

/// [`dot_f64`] for `f32`.
///
/// # Safety
/// As for [`dot_f64`].
#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn dot_f32(a: *const f32, b: *const f32, n: usize) -> Option<f32> {
    if crate::kernels::walk::level() != crate::kernels::walk::Level::Avx512 {
        return None;
    }
    // SAFETY: the processor has AVX-512; the caller's promise.
    Some(unsafe { x86::dot_f32(a, b, n) })
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    /// Elements that the kernels of `f32` widen at a time.
    const WIDE: usize = 64;

    /// Kernels of `f32` that compute in `f64` with those below.
    macro_rules! through_f64 {
        ($($name:ident $kernel:ident,)*) => {$(
            #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
            pub unsafe fn $name(a: *const f32, o: *mut f32, n: usize) {
                let mut buf = [0f64; WIDE];
                for i in (0..n).step_by(WIDE) {
                    let m = WIDE.min(n - i);
                    // SAFETY: the caller's promise: `n` elements are valid at `a` and `o`.
                    unsafe {
                        for (k, x) in buf[..m].iter_mut().enumerate() {
                            *x = *a.add(i + k) as f64;
                        }
                        $kernel(buf.as_ptr(), buf.as_mut_ptr(), m);
                        for (k, &x) in buf[..m].iter().enumerate() {
                            o.add(i + k).write(x as f32);
                        }
                    }
                }
            }
        )*};
        (pair $($name:ident $kernel:ident,)*) => {$(
            #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
            pub unsafe fn $name(
                a: *const f32, sa: usize, b: *const f32, sb: usize, o: *mut f32, n: usize,
            ) {
                let (mut x, mut y) = ([0f64; WIDE], [0f64; WIDE]);
                for i in (0..n).step_by(WIDE) {
                    let m = WIDE.min(n - i);
                    // SAFETY: the caller's promise: `n` elements are valid at `o`, and at `a` and
                    // `b` with their steps.
                    unsafe {
                        for k in 0..m {
                            x[k] = *a.add((i + k) * sa) as f64;
                            y[k] = *b.add((i + k) * sb) as f64;
                        }
                        $kernel(x.as_ptr(), 1, y.as_ptr(), sb, x.as_mut_ptr(), m);
                        for (k, &x) in x[..m].iter().enumerate() {
                            o.add(i + k).write(x as f32);
                        }
                    }
                }
            }
        )*};
    }
    through_f64! {
        cbrt_f32 cbrt_f64, arctan_f32 arctan_f64, arcsin_f32 arcsin_f64, arccos_f32 arccos_f64,
        arcsinh_f32 arcsinh_f64, arccosh_f32 arccosh_f64, arctanh_f32 arctanh_f64,
        exp2_f32 exp2_f64, log2_f32 log2_f64, log10_f32 log10_f64, sinh_f32 sinh_f64,
        cosh_f32 cosh_f64, expm1_f32 expm1_f64, log1p_f32 log1p_f64,
    }
    through_f64! { pair pow_f32 pow_f64, arctan2_f32 arctan2_f64, }

    /// `x + MAGIC` rounds `x` to an integer, held in the low bits of the sum: `1.5 * 2^52`.
    const MAGIC: f64 = 6755399441055744.0;

    const fn f(bits: u64) -> f64 {
        f64::from_bits(bits)
    }

    /// Runs `kernel` on every whole vector of 8 and once on the rest, with the lanes past the end
    /// masked: they read zeros and write nothing.
    #[inline(always)]
    unsafe fn each(a: *const f64, out: *mut f64, n: usize, kernel: impl Fn(__m512d) -> __m512d) {
        let mut i = 0;
        // SAFETY: the caller's promise that `n` elements are valid in both; masked lanes are not
        // touched.
        unsafe {
            while i + 8 <= n {
                let x = _mm512_loadu_pd(a.add(i));
                _mm512_storeu_pd(out.add(i), kernel(x));
                i += 8;
            }
            if i < n {
                let m: __mmask8 = (1u8 << (n - i)) - 1;
                let x = _mm512_maskz_loadu_pd(m, a.add(i));
                _mm512_mask_storeu_pd(out.add(i), m, kernel(x));
            }
        }
    }

    // 2^(j/16) for j in 0..16, as the nearest double and what it misses by.
    const EXP_HI: [f64; 16] = [
        f(0x3ff0000000000000),
        f(0x3ff0b5586cf9890f),
        f(0x3ff172b83c7d517b),
        f(0x3ff2387a6e756238),
        f(0x3ff306fe0a31b715),
        f(0x3ff3dea64c123422),
        f(0x3ff4bfdad5362a27),
        f(0x3ff5ab07dd485429),
        f(0x3ff6a09e667f3bcd),
        f(0x3ff7a11473eb0187),
        f(0x3ff8ace5422aa0db),
        f(0x3ff9c49182a3f090),
        f(0x3ffae89f995ad3ad),
        f(0x3ffc199bdd85529c),
        f(0x3ffd5818dcfba487),
        f(0x3ffea4afa2a490da),
    ];
    const EXP_LO: [f64; 16] = [
        0.0,
        f(0x3c98a62e4adc610b),
        f(0xbc819041b9d78a76),
        f(0x3c99b07eb6c70573),
        f(0x3c86f46ad23182e4),
        f(0x3c8ada0911f09ebc),
        f(0x3c7d4397afec42e2),
        f(0x3c96324c054647ad),
        f(0xbc9bdd3413b26456),
        f(0xbc841577ee04992f),
        f(0x3c96e9f156864b27),
        f(0x3c7c7c46b071f2be),
        f(0x3c97a1cd345dcc81),
        f(0x3c811065895048dd),
        f(0x3c82ed02d75b3707),
        f(0xbc9e9c23179c2893),
    ];

    /// One of 16 table entries for each lane, by the low 4 bits of `idx`.
    #[inline(always)]
    unsafe fn lookup(table: &[f64; 16], idx: __m512i) -> __m512d {
        // SAFETY: 16 elements are two vectors of 8.
        unsafe {
            let lo = _mm512_loadu_pd(table.as_ptr());
            let hi = _mm512_loadu_pd(table.as_ptr().add(8));
            _mm512_permutex2var_pd(lo, idx, hi)
        }
    }

    /// `2^(n/16) e^r` for an integer `n` held in the low bits of `z` and as a float, and `|r|` up to
    /// ln(2) / 32: 2^(j/16) for `j = n mod 16` from a table in two parts, `e^r - 1` from its Taylor
    /// series up to `r^7`, and the power of two by `vscalefpd`, which rounds once even where the
    /// result is subnormal and overflows or underflows in those lanes only.
    #[inline(always)]
    unsafe fn exp_tail(z: __m512d, n: __m512d, r: __m512d) -> __m512d {
        // SAFETY: AVX-512 F, which the caller has.
        unsafe {
            let c = |v: f64| _mm512_set1_pd(v);
            let idx = _mm512_castpd_si512(z);
            let t_hi = lookup(&EXP_HI, idx);
            let t_lo = lookup(&EXP_LO, idx);
            // e^r - 1 = r + r^2 (1/2 + r/6 + ... + r^5/5040).
            let q = _mm512_fmadd_pd(r, c(1.0 / 5040.0), c(1.0 / 720.0));
            let q = _mm512_fmadd_pd(q, r, c(1.0 / 120.0));
            let q = _mm512_fmadd_pd(q, r, c(1.0 / 24.0));
            let q = _mm512_fmadd_pd(q, r, c(1.0 / 6.0));
            let q = _mm512_fmadd_pd(q, r, c(0.5));
            let p = _mm512_fmadd_pd(_mm512_mul_pd(r, r), q, r);
            // 2^(j/16) (1 + p), with the small parts first so that one rounding is left.
            let e = _mm512_add_pd(_mm512_fmadd_pd(t_hi, p, t_lo), t_hi);
            _mm512_scalef_pd(e, _mm512_mul_pd(n, c(1.0 / 16.0)))
        }
    }

    /// `e^x`: `x = n ln(2) / 16 + r` with `|r| <= ln(2) / 32`. Inputs are clamped to where `e^x` is
    /// 0 or infinite anyway, infinities too; NaN goes through as NaN.
    #[inline(always)]
    unsafe fn exp_vec(x: __m512d) -> __m512d {
        const INV_LN2_16: f64 = f(0x40371547652b82fe);
        const LN2_16_HI: f64 = f(0x3fa62e42fefa39ef);
        const LN2_16_LO: f64 = f(0x3c3abc9e3b39803f);
        // SAFETY: AVX-512 F, which the caller has.
        unsafe {
            let c = |v: f64| _mm512_set1_pd(v);
            // `vmaxpd` and `vminpd` give their second operand where one is NaN: here `x`.
            let y = _mm512_min_pd(c(710.0), _mm512_max_pd(c(-746.0), x));
            let z = _mm512_fmadd_pd(y, c(INV_LN2_16), c(MAGIC));
            let n = _mm512_sub_pd(z, c(MAGIC));
            let r = _mm512_fnmadd_pd(n, c(LN2_16_HI), y);
            let r = _mm512_fnmadd_pd(n, c(LN2_16_LO), r);
            exp_tail(z, n, r)
        }
    }

    /// `2^x`: `x = n / 16 + t` with `|t| <= 1/32` exactly, `r = t ln(2)`.
    #[inline(always)]
    unsafe fn exp2_vec(x: __m512d) -> __m512d {
        const LN2: f64 = f(0x3fe62e42fefa39ef);
        // SAFETY: AVX-512 F, which the caller has.
        unsafe {
            let c = |v: f64| _mm512_set1_pd(v);
            let y = _mm512_min_pd(c(1025.0), _mm512_max_pd(c(-1080.0), x));
            let z = _mm512_fmadd_pd(y, c(16.0), c(MAGIC));
            let n = _mm512_sub_pd(z, c(MAGIC));
            let t = _mm512_fnmadd_pd(n, c(1.0 / 16.0), y);
            exp_tail(z, n, _mm512_mul_pd(t, c(LN2)))
        }
    }

    /// `sinh |x|` or `cosh |x|` (with `COSH`): with `|x| = n ln(2) / 16 + r`, `T = 2^(n/16) / 2` and
    /// `T' = 2^(-n/16) / 2` from the table of [`exp_tail`], `sinh |x| = (T - T') cosh r +
    /// (T + T') sinh r` and `cosh |x| = (T + T') cosh r + (T - T') sinh r`, the sums and differences
    /// of the table values exact in two parts. Computed at half that and doubled at the end, which
    /// is exact, they stay finite as long as the result does, and overflow where it does.
    #[inline(always)]
    unsafe fn hyperbolic<const COSH: bool>(x: __m512d) -> __m512d {
        const INV_LN2_16: f64 = f(0x40371547652b82fe);
        const LN2_16_HI: f64 = f(0x3fa62e42fefa39ef);
        const LN2_16_LO: f64 = f(0x3c3abc9e3b39803f);
        // SAFETY: AVX-512 F and DQ, which the caller has.
        unsafe {
            let c = |v: f64| _mm512_set1_pd(v);
            let ax = _mm512_abs_pd(x);
            let y = _mm512_min_pd(c(710.6), ax);
            let z = _mm512_fmadd_pd(y, c(INV_LN2_16), c(MAGIC));
            let n = _mm512_sub_pd(z, c(MAGIC));
            let r = _mm512_fnmadd_pd(n, c(LN2_16_HI), y);
            let r = _mm512_fnmadd_pd(n, c(LN2_16_LO), r);
            // -n in the low bits, for 2^(-n/16).
            let z2 = _mm512_sub_pd(c(MAGIC), n);
            let (i1, i2) = (_mm512_castpd_si512(z), _mm512_castpd_si512(z2));
            let s1 = _mm512_fmadd_pd(n, c(1.0 / 16.0), c(-2.0));
            let s2 = _mm512_fnmadd_pd(n, c(1.0 / 16.0), c(-2.0));
            let t_hi = _mm512_scalef_pd(lookup(&EXP_HI, i1), s1);
            let t_lo = _mm512_scalef_pd(lookup(&EXP_LO, i1), s1);
            let u_hi = _mm512_scalef_pd(lookup(&EXP_HI, i2), s2);
            let u_lo = _mm512_scalef_pd(lookup(&EXP_LO, i2), s2);
            let lo = _mm512_add_pd(t_lo, u_lo);
            let sum = _mm512_add_pd(t_hi, u_hi);
            let sum_lo = _mm512_add_pd(_mm512_add_pd(_mm512_sub_pd(t_hi, sum), u_hi), lo);
            let lo = _mm512_sub_pd(t_lo, u_lo);
            let dif = _mm512_sub_pd(t_hi, u_hi);
            let dif_lo = _mm512_add_pd(_mm512_sub_pd(_mm512_sub_pd(t_hi, dif), u_hi), lo);
            // cosh r - 1 and sinh r to well under an ULP for |r| <= ln(2) / 32.
            let r2 = _mm512_mul_pd(r, r);
            let ch = _mm512_fmadd_pd(r2, c(1.0 / 720.0), c(1.0 / 24.0));
            let ch = _mm512_fmadd_pd(ch, r2, c(0.5));
            let ch = _mm512_mul_pd(ch, r2);
            // sinh r - r.
            let sh = _mm512_fmadd_pd(r2, c(1.0 / 5040.0), c(1.0 / 120.0));
            let sh = _mm512_fmadd_pd(sh, r2, c(1.0 / 6.0));
            let sh = _mm512_mul_pd(_mm512_mul_pd(sh, r2), r);
            if COSH {
                let v = _mm512_fmadd_pd(dif, _mm512_add_pd(sh, r), sum_lo);
                let v = _mm512_add_pd(sum, _mm512_fmadd_pd(sum, ch, v));
                _mm512_add_pd(v, v)
            } else {
                // (T + T') r is about as large as T - T' for small n: their sum in two parts.
                let p = _mm512_mul_pd(sum, r);
                let p_lo = _mm512_fmsub_pd(sum, r, p);
                let s = _mm512_add_pd(dif, p);
                let b = _mm512_sub_pd(s, dif);
                let s_lo =
                    _mm512_add_pd(_mm512_sub_pd(dif, _mm512_sub_pd(s, b)), _mm512_sub_pd(p, b));
                let v = _mm512_add_pd(_mm512_add_pd(s_lo, p_lo), dif_lo);
                let v = _mm512_fmadd_pd(sum, sh, v);
                let v = _mm512_add_pd(s, _mm512_fmadd_pd(dif, ch, v));
                let v = _mm512_add_pd(v, v);
                // sinh is odd.
                _mm512_or_pd(v, _mm512_and_pd(x, c(-0.0)))
            }
        }
    }

    /// `e^x - 1`: as [`exp_vec`], with `2^(n/16) (1 + p) - 1` summed in two parts, so that only the
    /// last addition rounds even where it cancels.
    #[inline(always)]
    unsafe fn expm1_vec(x: __m512d) -> __m512d {
        const INV_LN2_16: f64 = f(0x40371547652b82fe);
        // ln(2) / 16 with 32 bits, so that n times it and x minus that are exact, and the rest.
        const LN2_16_HI: f64 = f(0x3fa62e42ff000000);
        const LN2_16_LO: f64 = f(0xbd8718432a1b0e26);
        // `vfixupimmpd` by the class of x: ±0 and NaN stay themselves, inf gives inf, -inf -1.
        const FIXUP: i64 = 0x0059_0122;
        // SAFETY: AVX-512 F, which the caller has.
        unsafe {
            let c = |v: f64| _mm512_set1_pd(v);
            let y = _mm512_min_pd(c(710.0), _mm512_max_pd(c(-746.0), x));
            let z = _mm512_fmadd_pd(y, c(INV_LN2_16), c(MAGIC));
            let n = _mm512_sub_pd(z, c(MAGIC));
            // r = r1 - n LN2_16_LO in two parts.
            let r1 = _mm512_fnmadd_pd(n, c(LN2_16_HI), y);
            let r = _mm512_fnmadd_pd(n, c(LN2_16_LO), r1);
            let r_lo = _mm512_fnmadd_pd(n, c(LN2_16_LO), _mm512_sub_pd(r1, r));
            let idx = _mm512_castpd_si512(z);
            let m = _mm512_mul_pd(n, c(1.0 / 16.0));
            let (th, tl) = (lookup(&EXP_HI, idx), lookup(&EXP_LO, idx));
            let t_hi = _mm512_scalef_pd(th, m);
            let t_lo = _mm512_scalef_pd(tl, m);
            let q = _mm512_fmadd_pd(r, c(1.0 / 5040.0), c(1.0 / 720.0));
            let q = _mm512_fmadd_pd(q, r, c(1.0 / 120.0));
            let q = _mm512_fmadd_pd(q, r, c(1.0 / 24.0));
            let q = _mm512_fmadd_pd(q, r, c(1.0 / 6.0));
            let q = _mm512_fmadd_pd(q, r, c(0.5));
            // e^r - 1 = r + rest, r in two parts.
            let rest = _mm512_fmadd_pd(_mm512_mul_pd(r, r), q, r_lo);
            // T e^r - 1 = (T - 1) + T r + T rest + ..., each sum with what it rounded off.
            let tp = _mm512_mul_pd(t_hi, r);
            let tp_lo = _mm512_fmadd_pd(t_hi, rest, _mm512_fmsub_pd(t_hi, r, tp));
            let d = _mm512_sub_pd(t_hi, c(1.0));
            let b = _mm512_sub_pd(d, t_hi);
            let d_lo = _mm512_add_pd(
                _mm512_sub_pd(t_hi, _mm512_sub_pd(d, b)),
                _mm512_sub_pd(c(-1.0), b),
            );
            let s = _mm512_add_pd(d, tp);
            let b = _mm512_sub_pd(s, d);
            let s_lo = _mm512_add_pd(_mm512_sub_pd(d, _mm512_sub_pd(s, b)), _mm512_sub_pd(tp, b));
            let lo = _mm512_add_pd(_mm512_add_pd(s_lo, d_lo), tp_lo);
            let lo = _mm512_add_pd(lo, _mm512_fmadd_pd(t_lo, _mm512_add_pd(r, rest), t_lo));
            let v = _mm512_add_pd(s, lo);
            // Above 40, e^x - 1 rounds to e^x, which is scaled last, so that it overflows where it
            // should and not in T alone.
            let big = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(x, c(40.0));
            let e = _mm512_add_pd(_mm512_fmadd_pd(th, _mm512_add_pd(r, rest), tl), th);
            let v = _mm512_mask_blend_pd(big, v, _mm512_scalef_pd(e, m));
            _mm512_fixupimm_pd::<0>(v, x, _mm512_set1_epi64(FIXUP))
        }
    }

    /// `ln(1 + x)`: `u = 1 + x` rounded, `ln u` as [`log_vec`], and `(x - (u - 1)) / u`, what the
    /// rounding of `u` lost, added to the small parts; where `u` is 1, `x` itself.
    #[inline(always)]
    unsafe fn log1p_vec(x: __m512d) -> __m512d {
        const LN2_HI: f64 = f(0x3fe62e42fefa3800);
        const LN2_LO: f64 = f(0x3d2ef35793c76730);
        // SAFETY: AVX-512 F, which the caller has.
        unsafe {
            let c = |v: f64| _mm512_set1_pd(v);
            let u = _mm512_add_pd(x, c(1.0));
            // What u lost, exactly: the larger of 1 and x first.
            let big = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(_mm512_abs_pd(x), c(1.0));
            let small_lost = _mm512_sub_pd(x, _mm512_sub_pd(u, c(1.0)));
            let big_lost = _mm512_sub_pd(c(1.0), _mm512_sub_pd(u, x));
            let lost = _mm512_mask_blend_pd(big, small_lost, big_lost);
            let (k, idx, r, rest, invc) = log_parts(u);
            // lost / u = lost 2^-k invc / (1 + r), and 1 / (1 + r) = 1 - r to well within what
            // this term needs: it is under an ULP of u.
            let t = _mm512_mul_pd(
                _mm512_scalef_pd(lost, _mm512_sub_pd(_mm512_setzero_pd(), k)),
                invc,
            );
            let lost_u = _mm512_fnmadd_pd(r, t, t);
            let w = _mm512_fmadd_pd(k, c(LN2_HI), lookup(&LOG_C_HI, idx));
            let hi = _mm512_add_pd(w, r);
            let hi_lo = _mm512_add_pd(_mm512_sub_pd(w, hi), r);
            let lo = _mm512_add_pd(hi_lo, lookup(&LOG_C_LO, idx));
            let lo = _mm512_fmadd_pd(k, c(LN2_LO), lo);
            let lo = _mm512_add_pd(lo, _mm512_add_pd(rest, lost_u));
            let v = log_edges(_mm512_add_pd(hi, lo), u);
            let one = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(u, c(1.0));
            _mm512_mask_blend_pd(one, v, x)
        }
    }

    /// [`exp_vec`] over a run.
    ///
    /// # Safety
    /// The processor has AVX-512 F and DQ; `n` elements are valid at `a` and `out`.
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn exp_f64(a: *const f64, out: *mut f64, n: usize) {
        // SAFETY: the caller's promises.
        unsafe { each(a, out, n, |x| exp_vec(x)) }
    }

    /// [`exp2_vec`] over a run.
    ///
    /// # Safety
    /// As for [`exp_f64`].
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn exp2_f64(a: *const f64, out: *mut f64, n: usize) {
        // SAFETY: the caller's promises.
        unsafe { each(a, out, n, |x| exp2_vec(x)) }
    }

    /// `sinh` over a run.
    ///
    /// # Safety
    /// As for [`exp_f64`].
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn sinh_f64(a: *const f64, out: *mut f64, n: usize) {
        // SAFETY: the caller's promises.
        unsafe { each(a, out, n, |x| hyperbolic::<false>(x)) }
    }

    /// `cosh` over a run.
    ///
    /// # Safety
    /// As for [`exp_f64`].
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn cosh_f64(a: *const f64, out: *mut f64, n: usize) {
        // SAFETY: the caller's promises.
        unsafe { each(a, out, n, |x| hyperbolic::<true>(x)) }
    }

    /// `expm1` over a run.
    ///
    /// # Safety
    /// As for [`exp_f64`].
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn expm1_f64(a: *const f64, out: *mut f64, n: usize) {
        // SAFETY: the caller's promises.
        unsafe { each(a, out, n, |x| expm1_vec(x)) }
    }

    /// `log1p` over a run.
    ///
    /// # Safety
    /// As for [`exp_f64`].
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn log1p_f64(a: *const f64, out: *mut f64, n: usize) {
        // SAFETY: the caller's promises.
        unsafe { each(a, out, n, |x| log1p_vec(x)) }
    }

    /// See [`super::dot_f64`].
    ///
    /// # Safety
    /// The processor has AVX-512 F; `n` elements are valid at `a` and `b`.
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn dot_f64(a: *const f64, b: *const f64, n: usize) -> f64 {
        // SAFETY: the caller's promises.
        unsafe {
            let mut acc = [_mm512_setzero_pd(); 4];
            let whole = n / 32 * 32;
            let mut i = 0;
            while i < whole {
                for (k, s) in acc.iter_mut().enumerate() {
                    let x = _mm512_loadu_pd(a.add(i + 8 * k));
                    let y = _mm512_loadu_pd(b.add(i + 8 * k));
                    *s = _mm512_add_pd(*s, _mm512_mul_pd(x, y));
                }
                i += 32;
            }
            // Lanes j and j + 16, j + 8, j + 4, j + 2, j + 1, as the portable code adds them.
            let v = _mm512_add_pd(_mm512_add_pd(acc[0], acc[2]), _mm512_add_pd(acc[1], acc[3]));
            let v4 = _mm256_add_pd(_mm512_castpd512_pd256(v), _mm512_extractf64x4_pd::<1>(v));
            let v2 = _mm_add_pd(_mm256_castpd256_pd128(v4), _mm256_extractf128_pd::<1>(v4));
            let mut s = _mm_cvtsd_f64(v2) + _mm_cvtsd_f64(_mm_unpackhi_pd(v2, v2));
            while i < n {
                s += *a.add(i) * *b.add(i);
                i += 1;
            }
            s
        }
    }

    /// [`dot_f64`] for `f32`: the 32 lanes are two vectors.
    ///
    /// # Safety
    /// As for [`dot_f64`].
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn dot_f32(a: *const f32, b: *const f32, n: usize) -> f32 {
        // SAFETY: the caller's promises.
        unsafe {
            let mut acc = [_mm512_setzero_ps(); 2];
            let whole = n / 32 * 32;
            let mut i = 0;
            while i < whole {
                for (k, s) in acc.iter_mut().enumerate() {
                    let x = _mm512_loadu_ps(a.add(i + 16 * k));
                    let y = _mm512_loadu_ps(b.add(i + 16 * k));
                    *s = _mm512_add_ps(*s, _mm512_mul_ps(x, y));
                }
                i += 32;
            }
            let v = _mm512_add_ps(acc[0], acc[1]);
            let v8 = _mm256_add_ps(_mm512_castps512_ps256(v), _mm512_extractf32x8_ps::<1>(v));
            let v4 = _mm_add_ps(_mm256_castps256_ps128(v8), _mm256_extractf128_ps::<1>(v8));
            let v2 = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
            let mut s = _mm_cvtss_f32(v2) + _mm_cvtss_f32(_mm_shuffle_ps::<1>(v2, v2));
            while i < n {
                s += *a.add(i) * *b.add(i);
                i += 1;
            }
            s
        }
    }

    // log(x) for `power`: x = 2^k z with z in [0.7056, 1.4112), cut into 32 pieces by the top
    // bits of `bits(x) - POW_OFF`; for piece i, 1/c rounded (1 for the piece holding 1, so that
    // nothing cancels near it) and -log of that in two parts.
    const POW_OFF: i64 = 0x3fe6955500000000;
    // max |r| 0.015306127215366727
    static POW_INVC: [f64; 32] = [
        f(0x3ff66c617ec77f0c),
        f(0x3ff5f15f6630e7dc),
        f(0x3ff57b8690f1c529),
        f(0x3ff50a858c6b08f0),
        f(0x3ff49e11753c5e5a),
        f(0x3ff435e5518d1f64),
        f(0x3ff3d1c17e93d6b1),
        f(0x3ff3716b2ecd8236),
        f(0x3ff314abf6b7673d),
        f(0x3ff2bb51662fd26b),
        f(0x3ff2652cace679a4),
        f(0x3ff21212487eb58f),
        f(0x3ff1c1d9bb364f1d),
        f(0x3ff1745d4a0cb24c),
        f(0x3ff12979c18939f0),
        f(0x3ff0e10e405cfde5),
        f(0x3ff09afc0735ecb4),
        f(0x3ff057264d2eb491),
        f(0x3ff0000000000000),
        f(0x3fef58d19e8c1d5c),
        f(0x3fee6a75324438c2),
        f(0x3fed89d92ef5684a),
        f(0x3fecb5d578a1e58b),
        f(0x3febed6240d33db0),
        f(0x3feb2f93bce0a1ed),
        f(0x3fea7b96868b6c40),
        f(0x3fe9d0ac88e2a17e),
        f(0x3fe92e2a614809fd),
        f(0x3fe8937521144e5a),
        f(0x3fe8000060000180),
        f(0x3fe7734c925ef877),
        f(0x3fe6ece5988cfaa3),
    ];
    static POW_LOGC_HI: [f64; 32] = [
        f(0xbfd599d720457272),
        f(0xbfd436f03414e00f),
        f(0xbfd2db8fae0e4040),
        f(0xbfd187658ec78ac5),
        f(0xbfd03a26b89bb3fa),
        f(0xbfcde71918000b67),
        f(0xbfcb66a91b2e84af),
        f(0xbfc8f28029c75c93),
        f(0xbfc68a28053dc70e),
        f(0xbfc42d30fbbd0dd9),
        f(0xbfc1db316e90fc54),
        f(0xbfbf278ac6c38325),
        f(0xbfbaad1c3e40b15d),
        f(0xbfb64663934718f0),
        f(0xbfb1f2b63227e8f9),
        f(0xbfab62e4117e2a77),
        f(0xbfa303f9f0112aa6),
        f(0xbf958f1144a983bd),
        f(0x0000000000000000),
        f(0x3f951d240aee9399),
        f(0x3fa9feca668e4fe7),
        f(0x3fb47da8df6ee975),
        f(0x3fbbc55e64efbad9),
        f(0x3fc16cc51e8bfc68),
        f(0x3fc4de794184d72e),
        f(0x3fc83912bec5e15f),
        f(0x3fcb7dbfa98d248d),
        f(0x3fcead9784139bf5),
        f(0x3fd0e4ceb8836fa0),
        f(0x3fd269611134d992),
        f(0x3fd3e4f2c78f07c8),
        f(0x3fd557ec3b71a7fe),
    ];
    static POW_LOGC_LO: [f64; 32] = [
        f(0x3c73513da1b34740),
        f(0x3c71c785ead2ade3),
        f(0xbc7bd521c7e1eaec),
        f(0xbc47246983dc0732),
        f(0xbc393ed0693d9c0a),
        f(0xbc62481cac014a5e),
        f(0x3c596a48ea5cae70),
        f(0xbc5466e3f7369560),
        f(0x3c5502cb18530f0e),
        f(0x3c614f2d08dd5241),
        f(0x3c317231c4b6ac70),
        f(0x3c52f50a9213acc4),
        f(0xbc5927d8436ed690),
        f(0x3c3169ce5b392571),
        f(0x3c5b905b2080512c),
        f(0xbc3079d817d13707),
        f(0xbc3ce99e34e48923),
        f(0xbbebcf47bf00746c),
        f(0x0000000000000000),
        f(0xbc26a1c5b09b3565),
        f(0x3c30dcc616ba5ee0),
        f(0x3c53a93355b95ee9),
        f(0xbc546b3db5e9d2ac),
        f(0xbc30d4e8f9d297e9),
        f(0xbc6f63de92295887),
        f(0x3c6ae3bbb37a9875),
        f(0x3c6538e7a299799b),
        f(0x3c602a651e77dc37),
        f(0xbc71b4e62021b015),
        f(0x3c7e11a588445ad5),
        f(0x3c677a249672a291),
        f(0x3c61affe856e1318),
    ];

    /// One of 32 table entries for each lane, by the low 5 bits of `idx`.
    #[inline(always)]
    unsafe fn lookup32(table: &[f64; 32], idx: __m512i) -> __m512d {
        // SAFETY: 32 elements are four vectors of 8.
        unsafe {
            let p = table.as_ptr();
            let lo = _mm512_permutex2var_pd(_mm512_loadu_pd(p), idx, _mm512_loadu_pd(p.add(8)));
            let hi =
                _mm512_permutex2var_pd(_mm512_loadu_pd(p.add(16)), idx, _mm512_loadu_pd(p.add(24)));
            _mm512_mask_blend_pd(_mm512_test_epi64_mask(idx, _mm512_set1_epi64(16)), lo, hi)
        }
    }

    /// `x^y` for `x > 0` (or `x < 0` and an integer `y`) normal, and the lanes where it is not
    /// computed here: other `x`, `x = 1`, NaN or infinite `y`, and results near or past the ends
    /// of the normal range. `log x` in two parts to some 2^-69 of its size: `k ln 2 + log c +
    /// log1p(r)` with `r = z / c - 1` exact in two parts, `|r| < 0.0154`, the sums of the large
    /// terms exact by TwoSum, `r^3 / 3` in two parts and the rest of `log1p(r)` from its series
    /// up to `r^12`; then `y log x` in two parts and `e^` that as in [`exp_vec`], with the low
    /// part added to the reduced argument.
    #[inline(always)]
    unsafe fn pow_vec(x: __m512d, y: __m512d) -> (__m512d, __mmask8) {
        const LN2_HI: f64 = f(0x3fe62e42fefa3800);
        const LN2_LO: f64 = f(0x3d2ef35793c76730);
        const THIRD_HI: f64 = f(0x3fd5555555555555);
        const THIRD_LO: f64 = f(0x3c75555555555555);
        const INV_LN2_16: f64 = f(0x40371547652b82fe);
        const LN2_16_HI: f64 = f(0x3fa62e42fefa39ef);
        const LN2_16_LO: f64 = f(0x3c3abc9e3b39803f);
        // SAFETY: AVX-512 F and DQ, which the caller has.
        unsafe {
            let c = |v: f64| _mm512_set1_pd(v);
            let ci = |v: i64| _mm512_set1_epi64(v);
            let two_sum = |a: __m512d, b: __m512d| {
                let s = _mm512_add_pd(a, b);
                let bb = _mm512_sub_pd(s, a);
                let e = _mm512_add_pd(_mm512_sub_pd(a, _mm512_sub_pd(s, bb)), _mm512_sub_pd(b, bb));
                (s, e)
            };
            // The same, for `|a| >= |b|` (or `a = 0`).
            let fast_two_sum = |a: __m512d, b: __m512d| {
                let s = _mm512_add_pd(a, b);
                (s, _mm512_sub_pd(b, _mm512_sub_pd(s, a)))
            };
            let ax = _mm512_abs_pd(x);
            let ix = _mm512_castpd_si512(ax);
            // Negative x: only for an integer y, odd y giving a negative result.
            let neg = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(x, c(0.0));
            let (mut yint, mut odd) = (0xff, 0);
            if neg != 0 {
                yint = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(_mm512_roundscale_pd::<0x08>(y), y);
                let half = _mm512_mul_pd(y, c(0.5));
                odd = yint
                    & _mm512_cmp_pd_mask::<_CMP_NEQ_UQ>(_mm512_roundscale_pd::<0x08>(half), half);
            }
            let normal = _mm512_cmplt_epu64_mask(
                _mm512_sub_epi64(ix, ci(0x0010_0000_0000_0000)),
                ci(0x7fe0_0000_0000_0000),
            );
            let one = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(ax, c(1.0));
            let tmp = _mm512_sub_epi64(ix, ci(POW_OFF));
            let i = _mm512_srli_epi64::<47>(tmp);
            let k = _mm512_srai_epi64::<52>(tmp);
            let z =
                _mm512_castsi512_pd(_mm512_sub_epi64(ix, _mm512_and_si512(tmp, ci(0xfff << 52))));
            let kd = _mm512_cvtepi64_pd(k);
            let invc = lookup32(&POW_INVC, i);
            let lc_hi = lookup32(&POW_LOGC_HI, i);
            let lc_lo = lookup32(&POW_LOGC_LO, i);
            // z / c = 1 + r + p_lo exactly.
            let p_hi = _mm512_mul_pd(z, invc);
            let p_lo = _mm512_fmsub_pd(z, invc, p_hi);
            let r = _mm512_sub_pd(p_hi, c(1.0));
            // |k ln 2| >= |log c| unless k = 0, where the sum is exact anyway.
            let (t1, e1) = fast_two_sum(_mm512_mul_pd(kd, c(LN2_HI)), lc_hi);
            let (t2, e2) = two_sum(t1, r);
            let ar = _mm512_mul_pd(r, c(-0.5));
            let ar2 = _mm512_mul_pd(ar, r);
            let e3 = _mm512_fmsub_pd(ar, r, ar2);
            // |t2| > r^2 / 2: t2 is r where c = 1, and of the size of log x elsewhere.
            let (hi, e4) = fast_two_sum(t2, ar2);
            // r^3 / 3 in two parts, into `hi`.
            let rr = _mm512_mul_pd(r, r);
            let rr_lo = _mm512_fmsub_pd(r, r, rr);
            let r3 = _mm512_mul_pd(r, rr);
            let r3_lo = _mm512_fmadd_pd(r, rr_lo, _mm512_fmsub_pd(r, rr, r3));
            let t = _mm512_mul_pd(r3, c(THIRD_HI));
            let t_lo = _mm512_fmadd_pd(r3, c(THIRD_LO), _mm512_fmsub_pd(r3, c(THIRD_HI), t));
            let t_lo = _mm512_fmadd_pd(r3_lo, c(THIRD_HI), t_lo);
            let (hi, e5) = fast_two_sum(hi, t);
            // log1p(r) - r + r^2 / 2 - r^3 / 3.
            let mut q = c(-1.0 / 12.0);
            for k in [11.0, -10.0, 9.0, -8.0, 7.0, -6.0, 5.0, -4.0] {
                q = _mm512_fmadd_pd(q, r, c(1.0 / k));
            }
            let p = _mm512_mul_pd(q, _mm512_mul_pd(rr, rr));
            // log1p(r + p_lo) - log1p(r) = p_lo / (1 + r) = p_lo (1 - r + r^2 - r^3), within.
            let u = _mm512_fmsub_pd(_mm512_fnmadd_pd(r, r, r), r, r);
            let lo = _mm512_fmadd_pd(kd, c(LN2_LO), lc_lo);
            let lo = _mm512_add_pd(lo, _mm512_add_pd(e1, e2));
            let lo = _mm512_add_pd(lo, _mm512_add_pd(e3, e4));
            let lo = _mm512_add_pd(lo, _mm512_fmadd_pd(p_lo, u, p_lo));
            let lo = _mm512_add_pd(lo, _mm512_add_pd(e5, t_lo));
            let lo = _mm512_add_pd(lo, p);
            let l_hi = _mm512_add_pd(hi, lo);
            let l_lo = _mm512_add_pd(_mm512_sub_pd(hi, l_hi), lo);
            // y log x = e_hi + e_lo.
            let e_hi = _mm512_mul_pd(y, l_hi);
            let e_lo = _mm512_fmadd_pd(y, l_lo, _mm512_fmsub_pd(y, l_hi, e_hi));
            let inside = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(_mm512_abs_pd(e_hi), c(708.0));
            let e = _mm512_min_pd(c(708.0), _mm512_max_pd(c(-708.0), e_hi));
            let zz = _mm512_fmadd_pd(e, c(INV_LN2_16), c(MAGIC));
            let n = _mm512_sub_pd(zz, c(MAGIC));
            let r = _mm512_fnmadd_pd(n, c(LN2_16_HI), e);
            let r = _mm512_fnmadd_pd(n, c(LN2_16_LO), r);
            let r = _mm512_add_pd(r, e_lo);
            let out = exp_tail(zz, n, r);
            let flip = _mm512_maskz_mov_pd(neg & odd, c(-0.0));
            let out = _mm512_xor_pd(out, flip);
            let good = normal & !one & inside & (!neg | yint);
            (out, !good)
        }
    }

    /// `power` over a run: see [`super::Pair`]. Lanes that [`pow_vec`] leaves are computed by
    /// `powf`, as the portable loop computes them all. `x^2`, `x^1`, `x^0.5` and `x^-1` are
    /// `x * x`, `x`, `sqrt(x)` and `1 / x`, correctly rounded like `powf`.
    ///
    /// # Safety
    /// The processor has AVX-512 F and DQ; `n` elements are valid at `out`, and at `a` and `b`
    /// where their steps are 1, one where they are 0.
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn pow_f64(
        a: *const f64,
        sa: usize,
        b: *const f64,
        sb: usize,
        out: *mut f64,
        n: usize,
    ) {
        // SAFETY: the caller's promises; masked lanes are not touched.
        unsafe {
            // NumPy's shortcuts for these exponents, which `powf` agrees with where they apply:
            // `square`, `reciprocal` and `sqrt` (but -0 and -inf, where `powf` differs).
            if sb == 0 {
                let each = |f: &dyn Fn(f64) -> f64| {
                    for i in 0..n {
                        *out.add(i) = f(*a.add(i * sa));
                    }
                };
                match *b {
                    2.0 => return each(&|x| x * x),
                    1.0 => return each(&|x| x),
                    -1.0 => return each(&|x| 1.0 / x),
                    0.5 => {
                        return each(&|x| {
                            if x.is_sign_negative() {
                                x.powf(0.5)
                            } else {
                                x.sqrt()
                            }
                        });
                    }
                    _ => {}
                }
            }
            let load = |p: *const f64, s: usize, i: usize, m: __mmask8| {
                if s == 0 {
                    _mm512_set1_pd(*p)
                } else {
                    _mm512_maskz_loadu_pd(m, p.add(i))
                }
            };
            let mut i = 0;
            while i < n {
                let m: __mmask8 = if n - i >= 8 {
                    0xff
                } else {
                    (1u8 << (n - i)) - 1
                };
                let (x, y) = (load(a, sa, i, m), load(b, sb, i, m));
                let (r, special) = pow_vec(x, y);
                _mm512_mask_storeu_pd(out.add(i), m, r);
                let mut left = special & m;
                if left != 0 {
                    let (mut xs, mut ys) = ([0.0; 8], [0.0; 8]);
                    _mm512_storeu_pd(xs.as_mut_ptr(), x);
                    _mm512_storeu_pd(ys.as_mut_ptr(), y);
                    while left != 0 {
                        let j = left.trailing_zeros() as usize;
                        *out.add(i + j) = xs[j].powf(ys[j]);
                        left &= left - 1;
                    }
                }
                i += 8;
            }
        }
    }

    // c = 3/4 + i/20 for i in 0..16: 1/c rounded, and ln(c) = -ln(1/c rounded) in two parts.
    const LOG_INVC: [f64; 16] = [
        f(0x3ff5555555555555),
        f(0x3ff4000000000000),
        f(0x3ff2d2d2d2d2d2d3),
        f(0x3ff1c71c71c71c72),
        f(0x3ff0d79435e50d79),
        f(0x3ff0000000000000),
        f(0x3fee79e79e79e79e),
        f(0x3fed1745d1745d17),
        f(0x3febd37a6f4de9bd),
        f(0x3feaaaaaaaaaaaab),
        f(0x3fe999999999999a),
        f(0x3fe89d89d89d89d9),
        f(0x3fe7b425ed097b42),
        f(0x3fe6db6db6db6db7),
        f(0x3fe611a7b9611a7c),
        f(0x3fe5555555555555),
    ];
    const LOG_C_HI: [f64; 16] = [
        f(0xbfd269621134e000),
        f(0xbfcc8ff7c79aa000),
        f(0xbfc4cd6b97964000),
        f(0xbfbaf8e8210a4000),
        f(0xbfaa431d5bcc0000),
        0.0,
        f(0x3fa8fb063ef30000),
        f(0x3fb8663f793c4000),
        f(0x3fc1e3b825dd0000),
        f(0x3fc7565011e4a000),
        f(0x3fcc8ff7c79aa000),
        f(0x3fd0ca937be1c000),
        f(0x3fd334e9e47d0000),
        f(0x3fd588c2d9133000),
        f(0x3fd7c7b282d0d000),
        f(0x3fd9f323ecbfa000),
    ];
    const LOG_C_LO: [f64; 16] = [
        f(0x3d31ba1f10522625),
        f(0x3d27794f689f8434),
        f(0xbd07946f9d8f5ca8),
        f(0xbcf60a1945b71373),
        f(0xbd292f8ec7d853af),
        0.0,
        f(0xbd3c0749d890e822),
        f(0x3d1b2409228c1d35),
        f(0x3d27b2367b02240b),
        f(0xbd3316c0a4ad975c),
        f(0xbd27814f689f8434),
        f(0xbd38948ad9a1799a),
        f(0x3d3fd65c790d9bb9),
        f(0x3d323cfd7d835820),
        f(0x3d31a8d8940804f8),
        f(0xbd3ecc3525ca2643),
    ];

    // (ln(1 + r) - r) / r^2 on [-1/59, 1/30], highest power first: within 1.4e-18.
    const LOG_Q: [f64; 9] = [
        f(0xbfb7f9653dc93b82),
        f(0x3fbc6c69c1e81989),
        f(0xbfc00019bf94c3d2),
        f(0x3fc249251cf2a7e8),
        f(0xbfc55555546a8332),
        f(0x3fc9999999934606),
        f(0xbfd0000000000152),
        f(0x3fd555555555555e),
        f(0xbfe0000000000000),
    ];

    // -log2(1/c rounded) and -log10(1/c rounded), each in two parts, the first a multiple of
    // 2^-42 (2^-43 for log10), so that k plus it (k log10(2) plus it) is exact.
    const LOG2_C_HI: [f64; 16] = [
        f(0xbfda8ff971811000),
        f(0xbfd49a784bcd2000),
        f(0xbfce02f51a35a000),
        f(0xbfc374d65d9e6000),
        f(0xbfb2f1b3bd2f8000),
        f(0x0),
        f(0x3fb20508f5480000),
        f(0x3fc199b728cba000),
        f(0x3fc9cf236bbec000),
        f(0x3fd0d58e42b1e000),
        f(0x3fd49a784bcd2000),
        f(0x3fd83988d0c1f000),
        f(0x3fdbb59b5fafc000),
        f(0x3fdf113baed30000),
        f(0x3fe12758696ea800),
        f(0x3fe2b803473f7800),
    ];
    const LOG2_C_LO: [f64; 16] = [
        f(0x3d368d64f1e45ceb),
        f(0x3d31d406db502403),
        f(0xbd3b18f2bcab8689),
        f(0xbcf2157bfadf3d03),
        f(0xbd3e11ec81235fcd),
        f(0x0),
        f(0xbd32036108027b6e),
        f(0xbd17b22715a1233b),
        f(0xbd38f6526908a1b2),
        f(0xbd37a8f75fb905da),
        f(0xbd31d9cc2d296ee4),
        f(0x3d382cab0050f5a9),
        f(0x3d3570ab0d4aa502),
        f(0x3d376ceb188f09b3),
        f(0xbd37608b91c41c26),
        f(0x3d368d64f1e45ceb),
    ];
    const LOG10_C_HI: [f64; 16] = [
        f(0xbfbffbfc2bbc8000),
        f(0xbfb8cf1838864000),
        f(0xbfb21199edc60000),
        f(0xbfa76d869b02c000),
        f(0xbf96cf9f8b078000),
        f(0x0),
        f(0x3f95b2a5ca1f8000),
        f(0x3fa5316c0a18c000),
        f(0x3faf13c98e834000),
        f(0x3fb44538de3b2000),
        f(0x3fb8cf1838864000),
        f(0x3fbd2b643bc12000),
        f(0x3fc0aec6e4a01000),
        f(0x3fc2b452cf222000),
        f(0x3fc4a7b4ea1c3000),
        f(0x3fc68a288b60b000),
    ];
    const LOG10_C_LO: [f64; 16] = [
        f(0x3d1ff91cd0d41d8b),
        f(0xbd2019365163f2fc),
        f(0xbd2d13788b99ebe0),
        f(0x3d2fcdc4a3e55038),
        f(0x3d221a4686402545),
        f(0x0),
        f(0xbd2c194235aca63e),
        f(0xbd222c31bb5c30c0),
        f(0x3d2fef9d50ee9a13),
        f(0x3d1fa95f55bbcc9e),
        f(0x3d2015bce2014e1f),
        f(0x3d13c71b21942e0c),
        f(0xbcbda66bec2e8621),
        f(0x3d23e8cb9bc1d5d7),
        f(0xbd22bae4ce1e2876),
        f(0x3d2ff426f7f36872),
    ];

    /// `x = 2^k m` with `m` in [3/4, 3/2), `c` the nearest of 3/4 + i/20 (1 itself near 1), and
    /// `ln x = k ln(2) + ln(c) + ln(1 + r) + rest`: `1 + r` is `m` times 1/c rounded, which is
    /// exactly `p_hi + p_lo` with `r = p_hi - 1` exact too, `|r| < 1/30`, and `ln(c)` is the
    /// logarithm of that 1/c. Gives `k`, the table index, `r`, `rest = ln(1 + r + p_lo) - r` and 1/c.
    #[inline(always)]
    unsafe fn log_parts(x: __m512d) -> (__m512d, __m512i, __m512d, __m512d, __m512d) {
        // SAFETY: AVX-512 F, which the caller has.
        unsafe {
            let c = |v: f64| _mm512_set1_pd(v);
            let m = _mm512_getmant_pd::<_MM_MANT_NORM_P75_1P5, _MM_MANT_SIGN_ZERO>(x);
            let e = _mm512_getexp_pd(x);
            // A mantissa below 1 was taken from [3/2, 2) halved.
            let below = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(m, c(1.0));
            let k = _mm512_mask_add_pd(e, below, e, c(1.0));
            // i = round(20 (m - 3/4)), in the low bits of z.
            let z = _mm512_fmadd_pd(m, c(20.0), c(MAGIC - 15.0));
            let idx = _mm512_castpd_si512(z);
            let invc = lookup(&LOG_INVC, idx);
            let p_hi = _mm512_mul_pd(m, invc);
            let p_lo = _mm512_fmsub_pd(m, invc, p_hi);
            let r = _mm512_sub_pd(p_hi, c(1.0));
            let q = c(LOG_Q[0]);
            let q = _mm512_fmadd_pd(q, r, c(LOG_Q[1]));
            let q = _mm512_fmadd_pd(q, r, c(LOG_Q[2]));
            let q = _mm512_fmadd_pd(q, r, c(LOG_Q[3]));
            let q = _mm512_fmadd_pd(q, r, c(LOG_Q[4]));
            let q = _mm512_fmadd_pd(q, r, c(LOG_Q[5]));
            let q = _mm512_fmadd_pd(q, r, c(LOG_Q[6]));
            let q = _mm512_fmadd_pd(q, r, c(LOG_Q[7]));
            let q = _mm512_fmadd_pd(q, r, c(LOG_Q[8]));
            // ln(1 + r + p_lo) = ln(1 + r) + p_lo (1 - r) to well under an ULP.
            let rest = _mm512_fmadd_pd(_mm512_mul_pd(r, r), q, _mm512_fnmadd_pd(p_lo, r, p_lo));
            (k, idx, r, rest, invc)
        }
    }

    /// `vfixupimmpd` by the class of x for the logarithms: NaN stays NaN, ±0 gives -inf, negative
    /// numbers and -inf NaN, inf inf; 1 and other positive numbers keep the computed result.
    #[inline(always)]
    unsafe fn log_edges(v: __m512d, x: __m512d) -> __m512d {
        // SAFETY: AVX-512 F, which the caller has.
        unsafe { _mm512_fixupimm_pd::<0>(v, x, _mm512_set1_epi64(0x0353_0422)) }
    }

    /// `ln x` from [`log_parts`]: `k ln(2) + ln(c)` is exact as the tables hold it, and `+ r` is
    /// kept in two parts, so that only the last addition rounds.
    #[inline(always)]
    unsafe fn log_vec(x: __m512d) -> __m512d {
        // ln(2) to a multiple of 2^-42, so that k ln(2) + ln(c) is exact for every k, and the rest.
        const LN2_HI: f64 = f(0x3fe62e42fefa3800);
        const LN2_LO: f64 = f(0x3d2ef35793c76730);
        // SAFETY: AVX-512 F, which the caller has.
        unsafe {
            let c = |v: f64| _mm512_set1_pd(v);
            let (k, idx, r, rest, _) = log_parts(x);
            let w = _mm512_fmadd_pd(k, c(LN2_HI), lookup(&LOG_C_HI, idx));
            // hi = w + r and what it rounded off: |w| > |r| unless w is 0.
            let hi = _mm512_add_pd(w, r);
            let hi_lo = _mm512_add_pd(_mm512_sub_pd(w, hi), r);
            let lo = _mm512_add_pd(hi_lo, lookup(&LOG_C_LO, idx));
            let lo = _mm512_fmadd_pd(k, c(LN2_LO), lo);
            log_edges(_mm512_add_pd(hi, _mm512_add_pd(lo, rest)), x)
        }
    }

    /// `log2 x` or `log10 x` from [`log_parts`]: `k log_b(2) + log_b(c)` from the tables, exact, and
    /// `ln(1 + r) / ln(b)` with `r / ln(b)` in two parts.
    #[inline(always)]
    unsafe fn log_base<const TEN: bool>(x: __m512d) -> __m512d {
        const INV_LN2: (f64, f64) = (f(0x3ff71547652b82fe), f(0x3c7777d0ffda0d24));
        const INV_LN10: (f64, f64) = (f(0x3fdbcb7b1526e50e), f(0x3c695355baaafad3));
        // log10(2) to a multiple of 2^-43, so that k log10(2) + log10(c) is exact, and the rest.
        const LOG10_2: (f64, f64) = (f(0x3fd34413509f7800), f(0x3d1fef311f12b358));
        // SAFETY: AVX-512 F, which the caller has.
        unsafe {
            let c = |v: f64| _mm512_set1_pd(v);
            let (k, idx, r, rest, _) = log_parts(x);
            let (inv, inv_lo) = if TEN { INV_LN10 } else { INV_LN2 };
            let (w, lc_lo) = if TEN {
                let w = _mm512_fmadd_pd(k, c(LOG10_2.0), lookup(&LOG10_C_HI, idx));
                let lo = _mm512_fmadd_pd(k, c(LOG10_2.1), lookup(&LOG10_C_LO, idx));
                (w, lo)
            } else {
                (
                    _mm512_add_pd(k, lookup(&LOG2_C_HI, idx)),
                    lookup(&LOG2_C_LO, idx),
                )
            };
            // u = r / ln(b) in two parts.
            let u = _mm512_mul_pd(r, c(inv));
            let u_lo = _mm512_fmadd_pd(r, c(inv_lo), _mm512_fmsub_pd(r, c(inv), u));
            // hi = w + u and what it rounded off: |w| > |u| unless w is 0.
            let hi = _mm512_add_pd(w, u);
            let hi_lo = _mm512_add_pd(_mm512_sub_pd(w, hi), u);
            let lo = _mm512_add_pd(_mm512_add_pd(hi_lo, u_lo), lc_lo);
            let lo = _mm512_fmadd_pd(rest, c(inv), lo);
            log_edges(_mm512_add_pd(hi, lo), x)
        }
    }

    /// [`log_vec`] over a run.
    ///
    /// # Safety
    /// As for [`exp_f64`].
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn log_f64(a: *const f64, out: *mut f64, n: usize) {
        // SAFETY: the caller's promises.
        unsafe { each(a, out, n, |x| log_vec(x)) }
    }

    /// `log2` over a run.
    ///
    /// # Safety
    /// As for [`exp_f64`].
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn log2_f64(a: *const f64, out: *mut f64, n: usize) {
        // SAFETY: the caller's promises.
        unsafe { each(a, out, n, |x| log_base::<false>(x)) }
    }

    /// `log10` over a run.
    ///
    /// # Safety
    /// As for [`exp_f64`].
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn log10_f64(a: *const f64, out: *mut f64, n: usize) {
        // SAFETY: the caller's promises.
        unsafe { each(a, out, n, |x| log_base::<true>(x)) }
    }
    /// The sign of `from` on `v`, whose sign bit is clear.
    #[inline(always)]
    unsafe fn with_sign(v: __m512d, from: __m512d) -> __m512d {
        // SAFETY: AVX-512 DQ, which the caller has.
        unsafe { _mm512_or_pd(v, _mm512_and_pd(from, _mm512_set1_pd(-0.0))) }
    }

    /// `tanh x` as [`crate::kernels::math::tanh`]: its polynomial below 0.625 and
    /// `1 - 2 / (e^2|x| + 1)` above, with [`exp_vec`]; `x` itself below 2^-28 and for NaN.
    #[inline(always)]
    unsafe fn tanh_vec(x: __m512d) -> __m512d {
        const P: [f64; 12] = [
            -0.3333333333333333,
            0.1333333333333305,
            -0.05396825396790577,
            0.02186948851935735,
            -0.00886323511036136,
            0.003592121835933438,
            -0.0014557760415549023,
            0.000589663660532036,
            -0.00023759985285443604,
            9.258867998788127e-05,
            -3.121994989253582e-05,
            6.493921966644326e-06,
        ];
        // SAFETY: AVX-512 F and DQ, which the caller has.
        unsafe {
            let c = |v: f64| _mm512_set1_pd(v);
            let a = _mm512_abs_pd(x);
            let s = _mm512_min_pd(a, c(300.0));
            let z = _mm512_mul_pd(s, s);
            let mut p = c(P[11]);
            for k in (0..11).rev() {
                p = _mm512_fmadd_pd(p, z, c(P[k]));
            }
            let near = _mm512_fmadd_pd(_mm512_mul_pd(s, z), p, s);
            let e = exp_vec(_mm512_add_pd(s, s));
            let far = _mm512_sub_pd(c(1.0), _mm512_div_pd(c(2.0), _mm512_add_pd(e, c(1.0))));
            let small = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(a, c(0.625));
            let v = with_sign(_mm512_mask_blend_pd(small, far, near), x);
            // NaN and below 2^-28: x.
            let keep =
                _mm512_cmp_pd_mask::<_CMP_NGE_UQ>(a, c(f64::from_bits(0x3e30_0000_0000_0000)));
            _mm512_mask_blend_pd(keep, v, x)
        }
    }

    /// `artanh x` as [`crate::kernels::math::arctanh`]: `0.5 log1p(2b + 2b^2 / (1 - b))` below
    /// 0.5 and `0.5 log1p(2b / (1 - b))` above, `b = |x|`, with [`log1p_vec`]. ±1 give ±inf,
    /// beyond them NaN; `x` itself below 2^-54 and for NaN.
    #[inline(always)]
    unsafe fn arctanh_vec(x: __m512d) -> __m512d {
        // SAFETY: AVX-512 F and DQ, which the caller has.
        unsafe {
            let c = |v: f64| _mm512_set1_pd(v);
            let b = _mm512_abs_pd(x);
            let small = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(b, c(0.5));
            let b2 = _mm512_add_pd(b, b);
            let num = _mm512_mask_mul_pd(b2, small, b2, b);
            let d = _mm512_div_pd(num, _mm512_sub_pd(c(1.0), b));
            let arg = _mm512_mask_add_pd(d, small, b2, d);
            let v = with_sign(_mm512_mul_pd(c(0.5), log1p_vec(arg)), x);
            let keep =
                _mm512_cmp_pd_mask::<_CMP_NGE_UQ>(b, c(f64::from_bits(0x3c90_0000_0000_0000)));
            _mm512_mask_blend_pd(keep, v, x)
        }
    }

    /// `arsinh x` as [`crate::kernels::math::arcsinh`]: `log1p(u + u^2 / (1 + sqrt(1 + u^2)))` up
    /// to 2, `log1p(2u + 1 / (sqrt(u^2 + 1) + u) - 1)` up to 2^28 and `log1p(u - 1) + ln 2`
    /// above, `u = |x|`; `x` itself below 2^-54, for infinities and NaN.
    #[inline(always)]
    unsafe fn arcsinh_vec(x: __m512d) -> __m512d {
        const BIG: f64 = 268435456.0;
        // SAFETY: AVX-512 F and DQ, which the caller has.
        unsafe {
            let c = |v: f64| _mm512_set1_pd(v);
            let a = _mm512_abs_pd(x);
            let finite = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(a, c(f64::INFINITY));
            let a = _mm512_mask_blend_pd(finite, c(1.0), a);
            let near = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(a, c(2.0));
            let large = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(a, c(BIG));
            let u = _mm512_min_pd(a, c(BIG));
            let uu = _mm512_mul_pd(u, u);
            let r = _mm512_sqrt_pd(_mm512_add_pd(uu, c(1.0)));
            let num = _mm512_mask_blend_pd(near, c(1.0), uu);
            let den = _mm512_mask_blend_pd(near, _mm512_add_pd(r, u), _mm512_add_pd(c(1.0), r));
            let d = _mm512_div_pd(num, den);
            let mid = _mm512_sub_pd(_mm512_add_pd(_mm512_add_pd(u, u), d), c(1.0));
            let arg = _mm512_mask_blend_pd(near, mid, _mm512_add_pd(u, d));
            let arg = _mm512_mask_blend_pd(large, arg, _mm512_sub_pd(a, c(1.0)));
            let v = log1p_vec(arg);
            let v = _mm512_mask_add_pd(v, large, v, c(std::f64::consts::LN_2));
            let v = with_sign(v, x);
            let tiny = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(
                _mm512_abs_pd(x),
                c(f64::from_bits(0x3c90_0000_0000_0000)),
            );
            _mm512_mask_blend_pd(tiny | !finite, v, x)
        }
    }

    /// `arcosh x` as [`crate::kernels::math::arccosh`]: `log1p(t + sqrt(2t + t^2))`, `t = x - 1`,
    /// with the root and the sum in two parts, up to 2; `log1p(2x - 1 / (x + sqrt(x^2 - 1)) - 1)`
    /// up to 2^28 and `log1p(x - 1) + ln 2` above. Below 1 NaN, +inf itself.
    #[inline(always)]
    unsafe fn arccosh_vec(x: __m512d) -> __m512d {
        const BIG: f64 = 268435456.0;
        // SAFETY: AVX-512 F and DQ, which the caller has.
        unsafe {
            let c = |v: f64| _mm512_set1_pd(v);
            // 1 and above, finite (NaN is not).
            let ok = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(x, c(1.0))
                & _mm512_cmp_pd_mask::<_CMP_LT_OQ>(x, c(f64::INFINITY));
            let a = _mm512_mask_blend_pd(ok, c(1.0), x);
            let near = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(a, c(2.0));
            let large = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(a, c(BIG));
            let t = _mm512_sub_pd(_mm512_min_pd(a, c(2.0)), c(1.0));
            let q = _mm512_fmadd_pd(t, t, _mm512_add_pd(t, t));
            let m = _mm512_min_pd(_mm512_max_pd(a, c(2.0)), c(BIG));
            let sq = _mm512_mask_blend_pd(near, _mm512_fmsub_pd(m, m, c(1.0)), q);
            let r = _mm512_sqrt_pd(sq);
            let num = _mm512_mask_blend_pd(near, c(1.0), _mm512_fnmadd_pd(r, r, q));
            let den = _mm512_mask_blend_pd(
                near,
                _mm512_add_pd(m, r),
                _mm512_max_pd(_mm512_add_pd(r, r), c(f64::MIN_POSITIVE)),
            );
            let quot = _mm512_div_pd(num, den);
            let hi = _mm512_add_pd(t, r);
            let lo = _mm512_add_pd(_mm512_sub_pd(r, _mm512_sub_pd(hi, t)), quot);
            let mid = _mm512_sub_pd(_mm512_sub_pd(_mm512_add_pd(m, m), quot), c(1.0));
            let arg = _mm512_mask_blend_pd(near, mid, hi);
            let arg = _mm512_mask_blend_pd(large, arg, _mm512_sub_pd(a, c(1.0)));
            let v = log1p_vec(arg);
            let corr = _mm512_div_pd(lo, _mm512_add_pd(c(1.0), hi));
            let v = _mm512_mask_add_pd(v, near, v, corr);
            let v = _mm512_mask_add_pd(v, large, v, c(std::f64::consts::LN_2));
            // NaN stays itself, +inf too; anything else below 1 is NaN.
            let edge = _mm512_mask_blend_pd(
                _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(x, x)
                    | _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(x, c(f64::INFINITY)),
                c(f64::from_bits(0xfff8_0000_0000_0000)),
                _mm512_add_pd(x, x),
            );
            _mm512_mask_blend_pd(ok, edge, v)
        }
    }

    /// `tanh` over a run.
    ///
    /// # Safety
    /// As for [`exp_f64`].
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn tanh_f64(a: *const f64, out: *mut f64, n: usize) {
        // SAFETY: the caller's promises.
        unsafe { each(a, out, n, |x| tanh_vec(x)) }
    }

    /// `arctanh` over a run.
    ///
    /// # Safety
    /// As for [`exp_f64`].
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn arctanh_f64(a: *const f64, out: *mut f64, n: usize) {
        // SAFETY: the caller's promises.
        unsafe { each(a, out, n, |x| arctanh_vec(x)) }
    }

    /// `arcsinh` over a run.
    ///
    /// # Safety
    /// As for [`exp_f64`].
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn arcsinh_f64(a: *const f64, out: *mut f64, n: usize) {
        // SAFETY: the caller's promises.
        unsafe { each(a, out, n, |x| arcsinh_vec(x)) }
    }

    /// `arccosh` over a run.
    ///
    /// # Safety
    /// As for [`exp_f64`].
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn arccosh_f64(a: *const f64, out: *mut f64, n: usize) {
        // SAFETY: the caller's promises.
        unsafe { each(a, out, n, |x| arccosh_vec(x)) }
    }
    /// `n / d` without a division instruction, for `d` that is normal and finite: the 14-bit
    /// reciprocal estimate, two Newton steps and the remainder of the quotient added back, which
    /// leaves it within an ULP of the correctly rounded quotient, mostly on it.
    #[inline(always)]
    unsafe fn div(n: __m512d, d: __m512d) -> __m512d {
        // SAFETY: AVX-512 F, which the caller has.
        unsafe {
            let one = _mm512_set1_pd(1.0);
            let r = _mm512_rcp14_pd(d);
            let r = _mm512_fmadd_pd(r, _mm512_fnmadd_pd(d, r, one), r);
            let r = _mm512_fmadd_pd(r, _mm512_fnmadd_pd(d, r, one), r);
            let q = _mm512_mul_pd(n, r);
            _mm512_fmadd_pd(r, _mm512_fnmadd_pd(d, q, n), q)
        }
    }

    /// fdlibm's rational `R(z)` of [`crate::kernels::math::arcsin`], for `z` up to 1/4, where its
    /// denominator stays between 0.4 and 1.
    #[inline(always)]
    unsafe fn asin_r_vec(z: __m512d) -> __m512d {
        const PS: [f64; 6] = [
            0.16666666666666666,
            -0.3255658186224009,
            0.20121253213486293,
            -0.04005553450067941,
            0.0007915349942898145,
            3.479331075960212e-05,
        ];
        const QS: [f64; 4] = [
            -2.403394911734414,
            2.0209457602335057,
            -0.6882839716054533,
            0.07703815055590194,
        ];
        // SAFETY: AVX-512 F, which the caller has.
        unsafe {
            let c = |v: f64| _mm512_set1_pd(v);
            let mut p = c(PS[5]);
            for k in (0..5).rev() {
                p = _mm512_fmadd_pd(p, z, c(PS[k]));
            }
            let p = _mm512_mul_pd(p, z);
            let mut q = c(QS[3]);
            for k in (0..3).rev() {
                q = _mm512_fmadd_pd(q, z, c(QS[k]));
            }
            let q = _mm512_fmadd_pd(q, z, c(1.0));
            div(p, q)
        }
    }

    const PIO2_HI: f64 = std::f64::consts::FRAC_PI_2;
    const PIO2_LO: f64 = 6.123233995736766e-17;

    /// What [`arcsin_vec`] and [`arccos_vec`] share: for `|x|` below 1/2 `z = x^2`, above
    /// `z = (1 - |x|) / 2`; `R(z)`, `s = sqrt(z)` (beyond ±1 the NaN of `sqrt(1 - |x|)`), `s` cut to
    /// its high 26 bits, `f`, and `c = (z - f^2) / (s + f)`, so that `s = f + c` to twice the
    /// precision.
    #[inline(always)]
    unsafe fn asin_parts(
        abs: __m512d,
        small: __mmask8,
        inside: __mmask8,
        s_: __m512d,
    ) -> (__m512d, __m512d, __m512d, __m512d, __m512d, __m512d) {
        // SAFETY: AVX-512 F and DQ, which the caller has.
        unsafe {
            let c = |v: f64| _mm512_set1_pd(v);
            let a = _mm512_mask_blend_pd(inside, c(0.75), abs);
            let b = _mm512_mask_blend_pd(small, a, c(0.75));
            let z_far = _mm512_mul_pd(_mm512_sub_pd(c(1.0), b), c(0.5));
            let z = _mm512_mask_blend_pd(small, z_far, _mm512_mul_pd(s_, s_));
            let r = asin_r_vec(z);
            let root_of = _mm512_mask_blend_pd(inside, _mm512_sub_pd(c(1.0), abs), z);
            let s = _mm512_sqrt_pd(root_of);
            let f = _mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(s),
                _mm512_set1_epi64(0xffff_ffff_0000_0000_u64 as i64),
            ));
            let den = _mm512_mask_blend_pd(small | !inside, _mm512_add_pd(s, f), c(1.0));
            let cc = div(_mm512_fnmadd_pd(f, f, z), den);
            (b, z, r, s, f, cc)
        }
    }

    /// `asin x` as [`crate::kernels::math::arcsin`], without its divisions.
    #[inline(always)]
    unsafe fn arcsin_vec(x: __m512d) -> __m512d {
        // SAFETY: AVX-512 F and DQ, which the caller has.
        unsafe {
            let c = |v: f64| _mm512_set1_pd(v);
            let abs = _mm512_abs_pd(x);
            let tiny = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(abs, c(f(0x3e50_0000_0000_0000)));
            let small = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(abs, c(0.5));
            let inside = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(abs, c(1.0));
            let one = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(abs, c(1.0));
            let s_ = _mm512_mask_blend_pd(small, c(0.25), abs);
            let s_ = _mm512_mask_blend_pd(tiny, s_, _mm512_setzero_pd());
            let (b, _z, r, s, f, cc) = asin_parts(abs, small, inside, s_);
            let near = _mm512_fmadd_pd(s_, r, s_);
            let two = c(2.0);
            let steep = _mm512_sub_pd(
                c(PIO2_HI),
                _mm512_sub_pd(_mm512_mul_pd(two, _mm512_fmadd_pd(s, r, s)), c(PIO2_LO)),
            );
            // pi/4 - (2 s r - (PIO2_LO - 2 c) - (pi/4 - 2 f)).
            let t1 = _mm512_mul_pd(_mm512_mul_pd(two, s), r);
            let t2 = _mm512_fnmadd_pd(two, cc, c(PIO2_LO));
            let t3 = _mm512_fnmadd_pd(two, f, c(0.5 * PIO2_HI));
            let mid = _mm512_sub_pd(c(0.5 * PIO2_HI), _mm512_sub_pd(_mm512_sub_pd(t1, t2), t3));
            let is_steep = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(b, c(0.975));
            let far = _mm512_mask_blend_pd(is_steep, mid, steep);
            let v = _mm512_mask_blend_pd(small, far, near);
            let edge = _mm512_mask_blend_pd(one, s, c(PIO2_HI));
            let v = _mm512_mask_blend_pd(inside, edge, v);
            let v = _mm512_mask_add_pd(v, tiny, v, abs);
            with_sign(v, x)
        }
    }

    /// `acos x` as [`crate::kernels::math::arccos`], without its divisions.
    #[inline(always)]
    unsafe fn arccos_vec(x: __m512d) -> __m512d {
        // SAFETY: AVX-512 F and DQ, which the caller has.
        unsafe {
            let c = |v: f64| _mm512_set1_pd(v);
            let abs = _mm512_abs_pd(x);
            let negative = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(x, _mm512_setzero_pd());
            let small = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(abs, c(0.5));
            let inside = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(abs, c(1.0));
            let one = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(abs, c(1.0));
            let below_57 = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(abs, c(f(0x3c60_0000_0000_0000)));
            let s_ = _mm512_mask_blend_pd(small, c(0.25), x);
            let s_ = _mm512_mask_blend_pd(below_57, s_, _mm512_setzero_pd());
            let (_b, _z, r, s, f, cc) = asin_parts(abs, small, inside, s_);
            // pi/2 - (s_ - (PIO2_LO - s_ r)).
            let near = _mm512_sub_pd(
                c(PIO2_HI),
                _mm512_sub_pd(s_, _mm512_fnmadd_pd(s_, r, c(PIO2_LO))),
            );
            let two = c(2.0);
            let w = _mm512_fmsub_pd(r, s, c(PIO2_LO));
            let below = _mm512_mul_pd(two, _mm512_sub_pd(c(PIO2_HI), _mm512_add_pd(s, w)));
            let w = _mm512_fmadd_pd(r, s, cc);
            let above = _mm512_mul_pd(two, _mm512_add_pd(f, w));
            let far = _mm512_mask_blend_pd(negative, above, below);
            let v = _mm512_mask_blend_pd(small, far, near);
            let edge_one = _mm512_mask_blend_pd(negative, _mm512_setzero_pd(), c(2.0 * PIO2_HI));
            let edge = _mm512_mask_blend_pd(one, s, edge_one);
            _mm512_mask_blend_pd(inside, edge, v)
        }
    }

    /// `arcsin` over a run.
    ///
    /// # Safety
    /// As for [`exp_f64`].
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn arcsin_f64(a: *const f64, out: *mut f64, n: usize) {
        // SAFETY: the caller's promises.
        unsafe { each(a, out, n, |x| arcsin_vec(x)) }
    }

    /// `arccos` over a run.
    ///
    /// # Safety
    /// As for [`exp_f64`].
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn arccos_f64(a: *const f64, out: *mut f64, n: usize) {
        // SAFETY: the caller's promises.
        unsafe { each(a, out, n, |x| arccos_vec(x)) }
    }
    /// [`crate::kernels::math::arctan`] of `a`, from 2^-27 to 2^66, plus a small correction `c`
    /// added before the last rounding: fdlibm's four reference points and polynomial.
    #[inline(always)]
    unsafe fn atan_core(a: __m512d, cor: __m512d) -> __m512d {
        const ATANHI: [f64; 4] = [
            0.4636476090008061,
            std::f64::consts::FRAC_PI_4,
            0.982793723247329,
            std::f64::consts::FRAC_PI_2,
        ];
        const ATANLO: [f64; 4] = [
            2.2698777452961687e-17,
            3.061616997868383e-17,
            1.3903311031230998e-17,
            6.123233995736766e-17,
        ];
        const AT: [f64; 11] = [
            0.3333333333333293,
            -0.19999999999876483,
            0.14285714272503466,
            -0.11111110405462356,
            0.09090887133436507,
            -0.0769187620504483,
            0.06661073137387531,
            -0.058335701337905735,
            0.049768779946159324,
            -0.036531572744216916,
            0.016285820115365782,
        ];
        // SAFETY: AVX-512 F, which the caller has.
        unsafe {
            let c = |v: f64| _mm512_set1_pd(v);
            let ge = |t: f64| _mm512_cmp_pd_mask::<_CMP_GE_OQ>(a, c(t));
            let (id0, id1, id2, id3) = (
                ge(7.0 / 16.0),
                ge(11.0 / 16.0),
                ge(19.0 / 16.0),
                ge(39.0 / 16.0),
            );
            let num = _mm512_mask_blend_pd(id0, a, _mm512_fmsub_pd(c(2.0), a, c(1.0)));
            let num = _mm512_mask_blend_pd(id1, num, _mm512_sub_pd(a, c(1.0)));
            let num = _mm512_mask_blend_pd(id2, num, _mm512_sub_pd(a, c(1.5)));
            let num = _mm512_mask_blend_pd(id3, num, c(-1.0));
            let den = _mm512_mask_blend_pd(id0, c(1.0), _mm512_add_pd(c(2.0), a));
            let den = _mm512_mask_blend_pd(id1, den, _mm512_add_pd(a, c(1.0)));
            let den = _mm512_mask_blend_pd(id2, den, _mm512_fmadd_pd(c(1.5), a, c(1.0)));
            let den = _mm512_mask_blend_pd(id3, den, a);
            let y = _mm512_div_pd(num, den);
            let z = _mm512_mul_pd(y, y);
            let w = _mm512_mul_pd(z, z);
            let mut s1 = c(AT[10]);
            for k in [8, 6, 4, 2, 0] {
                s1 = _mm512_fmadd_pd(w, s1, c(AT[k]));
            }
            let s1 = _mm512_mul_pd(z, s1);
            let mut s2 = c(AT[9]);
            for k in [7, 5, 3, 1] {
                s2 = _mm512_fmadd_pd(w, s2, c(AT[k]));
            }
            let s2 = _mm512_mul_pd(w, s2);
            let pick = |t: &[f64; 4]| {
                let v = _mm512_mask_blend_pd(id1, c(t[0]), c(t[1]));
                let v = _mm512_mask_blend_pd(id2, v, c(t[2]));
                _mm512_mask_blend_pd(id3, v, c(t[3]))
            };
            let (hi, lo) = (pick(&ATANHI), pick(&ATANLO));
            let ys = _mm512_mul_pd(y, _mm512_add_pd(s1, s2));
            let near = _mm512_sub_pd(y, _mm512_sub_pd(ys, cor));
            let far = _mm512_sub_pd(
                hi,
                _mm512_sub_pd(_mm512_sub_pd(_mm512_sub_pd(ys, lo), cor), y),
            );
            _mm512_mask_blend_pd(id0, near, far)
        }
    }

    /// `atan x` as [`crate::kernels::math::arctan`]: `x` itself below 2^-27 and for NaN.
    #[inline(always)]
    unsafe fn arctan_vec(x: __m512d) -> __m512d {
        // SAFETY: AVX-512 F and DQ, which the caller has.
        unsafe {
            let c = |v: f64| _mm512_set1_pd(v);
            let abs = _mm512_abs_pd(x);
            let a = _mm512_min_pd(
                _mm512_max_pd(abs, c(f(0x3e40_0000_0000_0000))),
                c(f(0x4410_0000_0000_0000)),
            );
            let v = with_sign(atan_core(a, _mm512_setzero_pd()), x);
            // Below 2^-27 and NaN: x.
            let keep = _mm512_cmp_pd_mask::<_CMP_NGE_UQ>(abs, c(f(0x3e40_0000_0000_0000)));
            _mm512_mask_blend_pd(keep, v, x)
        }
    }

    /// `atan2(y, x)` over a run, `y` from `a` and `x` from `b`: see [`super::Pair`]. Lanes where
    /// either is 0, infinite or NaN, where their exponents are more than 60 apart, or where both
    /// are below 2^-400 are left to [`crate::kernels::math::arctan2`]; the rest compute
    /// `atan(|y| / |x|)` with the rounding error of the division added back, as it does.
    ///
    /// # Safety
    /// As for [`pow_f64`].
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn arctan2_f64(
        a: *const f64,
        sa: usize,
        b: *const f64,
        sb: usize,
        out: *mut f64,
        n: usize,
    ) {
        const PI_HI: f64 = std::f64::consts::PI;
        const PI_LO: f64 = 1.2246467991473532e-16;
        // SAFETY: the caller's promises; masked lanes are not touched.
        unsafe {
            let c = |v: f64| _mm512_set1_pd(v);
            let load = |p: *const f64, s: usize, i: usize, m: __mmask8| {
                if s == 0 {
                    _mm512_set1_pd(*p)
                } else {
                    _mm512_maskz_loadu_pd(m, p.add(i))
                }
            };
            let mut i = 0;
            while i < n {
                let m: __mmask8 = if n - i >= 8 {
                    0xff
                } else {
                    (1u8 << (n - i)) - 1
                };
                let (y, x) = (load(a, sa, i, m), load(b, sb, i, m));
                let (ay, ax) = (_mm512_abs_pd(y), _mm512_abs_pd(x));
                let usable = |v: __m512d| {
                    _mm512_cmp_pd_mask::<_CMP_LT_OQ>(v, c(f64::INFINITY))
                        & _mm512_cmp_pd_mask::<_CMP_GT_OQ>(v, _mm512_setzero_pd())
                };
                let gap = _mm512_abs_pd(_mm512_sub_pd(_mm512_getexp_pd(ay), _mm512_getexp_pd(ax)));
                let tiny_both = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(
                    _mm512_max_pd(ay, ax),
                    c(f(0x26f0_0000_0000_0000)),
                );
                let regular = usable(ay)
                    & usable(ax)
                    & _mm512_cmp_pd_mask::<_CMP_LE_OQ>(gap, c(60.0))
                    & !tiny_both;
                let one = c(1.0);
                let (fy, fx) = (
                    _mm512_mask_blend_pd(regular, one, ay),
                    _mm512_mask_blend_pd(regular, one, ax),
                );
                let q = _mm512_div_pd(fy, fx);
                let r = _mm512_fnmadd_pd(q, fx, fy);
                // (r / x) / (1 + q^2) as one quotient; where that denominator would overflow the
                // correction is far below an ULP, and the largest double makes it so.
                let den = _mm512_min_pd(_mm512_mul_pd(fx, _mm512_fmadd_pd(q, q, one)), c(f64::MAX));
                let cor = div(r, den);
                let qa = _mm512_max_pd(q, c(f(0x3e40_0000_0000_0000)));
                let v = atan_core(qa, cor);
                // Ratios below 2^-27: the ratio itself, as `arctan` takes them.
                let small = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(q, c(f(0x3e40_0000_0000_0000)));
                let v = _mm512_mask_blend_pd(small, v, q);
                let left = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(x, _mm512_setzero_pd());
                let w = _mm512_sub_pd(c(PI_HI), _mm512_sub_pd(v, c(PI_LO)));
                let v = with_sign(_mm512_mask_blend_pd(left, v, w), y);
                _mm512_mask_storeu_pd(out.add(i), m, v);
                let mut rest = !regular & m;
                if rest != 0 {
                    let (mut ys, mut xs) = ([0.0; 8], [0.0; 8]);
                    _mm512_storeu_pd(ys.as_mut_ptr(), y);
                    _mm512_storeu_pd(xs.as_mut_ptr(), x);
                    while rest != 0 {
                        let j = rest.trailing_zeros() as usize;
                        *out.add(i + j) = crate::kernels::math::arctan2(ys[j], xs[j]);
                        rest &= rest - 1;
                    }
                }
                i += 8;
            }
        }
    }

    /// `arctan` over a run.
    ///
    /// # Safety
    /// As for [`exp_f64`].
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn arctan_f64(a: *const f64, out: *mut f64, n: usize) {
        // SAFETY: the caller's promises.
        unsafe { each(a, out, n, |x| arctan_vec(x)) }
    }
    // m^(-1/3) on [1, 2) in 16 pieces, as A + B m: the tangent at each middle, within 2.1e-4.
    const CBRT_A: [f64; 16] = [
        1.319726941759874,
        1.2940946683747128,
        1.270344430946058,
        1.2482469887376806,
        1.2276110165974794,
        1.2082753369589778,
        1.1901030223683013,
        1.1729768567158307,
        1.1567957988097761,
        1.141472195859549,
        1.126929565238307,
        1.1131008119590569,
        1.0999267838361806,
        1.087355090966775,
        1.0753391340113472,
        1.0638372988241342,
    ];
    const CBRT_B: [f64; 16] = [
        -0.31993380406299976,
        -0.2957930670570772,
        -0.274669066150499,
        -0.2560506643564473,
        -0.23953385689706913,
        -0.2247954115272517,
        -0.21157387064325356,
        -0.1996556351856733,
        -0.188864620213841,
        -0.17905446209561554,
        -0.17010257588502745,
        -0.1619055726485901,
        -0.15437568895946394,
        -0.1474379784361729,
        -0.14102808314902915,
        -0.1350904506443345,
    ];

    /// `x^(1/3)` without a division: `|x| = m 2^e` by `vgetmantpd` and `vgetexppd` (subnormal
    /// numbers too), `e = 3q + k`, `u = m 2^k`; `m^(-1/3)` from a table and two Newton steps,
    /// which need no division for the inverse root, then `u^(1/3) = u y^2` and one more step on it
    /// with `u - t^3` to twice the precision, and `2^q`. Zeros, infinities and NaN are themselves.
    #[inline(always)]
    unsafe fn cbrt_vec(x: __m512d) -> __m512d {
        // SAFETY: AVX-512 F and DQ, which the caller has.
        unsafe {
            let c = |v: f64| _mm512_set1_pd(v);
            let a = _mm512_abs_pd(x);
            let m = _mm512_getmant_pd::<_MM_MANT_NORM_1_2, _MM_MANT_SIGN_ZERO>(a);
            let e = _mm512_getexp_pd(a);
            let q =
                _mm512_roundscale_pd::<0x09>(_mm512_mul_pd(_mm512_add_pd(e, c(0.5)), c(1.0 / 3.0)));
            let k = _mm512_fnmadd_pd(c(3.0), q, e);
            let idx = _mm512_srli_epi64::<48>(_mm512_castpd_si512(m));
            let mut y = _mm512_fmadd_pd(lookup(&CBRT_B, idx), m, lookup(&CBRT_A, idx));
            let third = c(1.0 / 3.0);
            for _ in 0..2 {
                // y + y (1 - m y^3) / 3.
                let d = _mm512_fnmadd_pd(_mm512_mul_pd(m, y), _mm512_mul_pd(y, y), c(1.0));
                y = _mm512_fmadd_pd(_mm512_mul_pd(y, third), d, y);
            }
            // u^(-1/3) = m^(-1/3) 2^(-k/3).
            let k1 = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(k, c(1.0));
            let k2 = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(k, c(2.0));
            let kf = _mm512_mask_blend_pd(k1, c(1.0), c(0.7937005259840998));
            let kf = _mm512_mask_blend_pd(k2, kf, c(0.6299605249474366));
            let y = _mm512_mul_pd(y, kf);
            let u = _mm512_scalef_pd(m, k);
            let y2 = _mm512_mul_pd(y, y);
            let t = _mm512_mul_pd(u, y2);
            // t + (u - t^3) y^2 / 3, with t^2 in two parts.
            let t2 = _mm512_mul_pd(t, t);
            let t2_lo = _mm512_fmsub_pd(t, t, t2);
            let r = _mm512_fnmadd_pd(t2_lo, t, _mm512_fnmadd_pd(t2, t, u));
            let t = _mm512_fmadd_pd(r, _mm512_mul_pd(y2, third), t);
            let v = with_sign(_mm512_scalef_pd(t, q), x);
            // 0, infinities and NaN: x.
            let plain = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(a, c(f64::INFINITY))
                & _mm512_cmp_pd_mask::<_CMP_GT_OQ>(a, _mm512_setzero_pd());
            _mm512_mask_blend_pd(plain, x, v)
        }
    }

    /// `cbrt` over a run.
    ///
    /// # Safety
    /// As for [`exp_f64`].
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn cbrt_f64(a: *const f64, out: *mut f64, n: usize) {
        // SAFETY: the caller's promises.
        unsafe { each(a, out, n, |x| cbrt_vec(x)) }
    }
    /// The low 32 bits of each lane cleared.
    #[inline(always)]
    unsafe fn high_word(v: __m512d) -> __m512d {
        // SAFETY: AVX-512 F, which the caller has.
        unsafe {
            _mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(v),
                _mm512_set1_epi64(0xffff_ffff_0000_0000_u64 as i64),
            ))
        }
    }

    /// `tan x` as [`crate::kernels::math::tan`] for `|x|` below
    /// [`crate::kernels::math::TRIG_MEDIUM`]: fdlibm's reduction by pi/2 in four parts and its
    /// `__kernel_tan`. Lanes at or above it (finite) come back in the mask, for the full reduction.
    #[inline(always)]
    unsafe fn tan_vec(x: __m512d) -> (__m512d, __mmask8) {
        const INVPIO2: f64 = std::f64::consts::FRAC_2_PI;
        const PIO2_1: f64 = 1.5707963267341256;
        const PIO2_2: f64 = 6.077100506303966e-11;
        const PIO2_3: f64 = 2.0222662487111665e-21;
        const PIO2_3T: f64 = 8.4784276603689e-32;
        const T: [f64; 13] = [
            0.3333333333333341,
            0.13333333333320124,
            0.05396825397622605,
            0.021869488294859542,
            0.0088632398235993,
            0.0035920791075913124,
            0.0014562094543252903,
            0.0005880412408202641,
            0.0002464631348184699,
            7.817944429395571e-5,
            7.140724913826082e-5,
            -1.8558637485527546e-5,
            2.590730518636337e-5,
        ];
        const PIO4: f64 = std::f64::consts::FRAC_PI_4;
        const PIO4LO: f64 = 3.061616997868383e-17;
        // SAFETY: AVX-512 F and DQ, which the caller has.
        unsafe {
            let c = |v: f64| _mm512_set1_pd(v);
            let abs = _mm512_abs_pd(x);
            let medium = c(f(crate::kernels::math::TRIG_MEDIUM));
            let full = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(abs, medium)
                & _mm512_cmp_pd_mask::<_CMP_LT_OQ>(abs, c(f64::INFINITY));
            // Below 2^-27: 2^-27 of the sign for the arithmetic, x itself at the end.
            let tiny = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(abs, c(f(0x3e40_0000_0000_0000)));
            let xs = _mm512_mask_blend_pd(tiny, x, with_sign(c(f(0x3e40_0000_0000_0000)), x));
            // Lanes for the full reduction and infinities compute with 1.
            let usable = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(abs, medium);
            let xs = _mm512_mask_blend_pd(usable, c(1.0), xs);
            let k = _mm512_add_pd(_mm512_mul_pd(xs, c(INVPIO2)), c(MAGIC));
            let n = _mm512_castpd_si512(k);
            let fk = _mm512_sub_pd(k, c(MAGIC));
            let r = _mm512_fnmadd_pd(fk, c(PIO2_1), xs);
            let w = _mm512_mul_pd(fk, c(PIO2_2));
            let t = r;
            let r = _mm512_sub_pd(t, w);
            let e2 = _mm512_sub_pd(_mm512_sub_pd(t, r), w);
            let w = _mm512_mul_pd(fk, c(PIO2_3));
            let t = r;
            let r = _mm512_sub_pd(t, w);
            let e3 = _mm512_sub_pd(_mm512_sub_pd(t, r), w);
            let w = _mm512_sub_pd(_mm512_sub_pd(_mm512_mul_pd(fk, c(PIO2_3T)), e3), e2);
            let y0 = _mm512_sub_pd(r, w);
            let y1 = _mm512_sub_pd(_mm512_sub_pd(r, y0), w);
            let odd = _mm512_test_epi64_mask(n, _mm512_set1_epi64(1));
            // __kernel_tan of y0 + y1.
            let negative = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(y0, _mm512_setzero_pd());
            let big =
                _mm512_cmp_pd_mask::<_CMP_GE_OQ>(_mm512_abs_pd(y0), c(f(0x3fe5_9428_0000_0000)));
            let neg = |v: __m512d| _mm512_mask_sub_pd(v, negative, _mm512_setzero_pd(), v);
            let (xa, ya) = (neg(y0), neg(y1));
            let xb = _mm512_add_pd(_mm512_sub_pd(c(PIO4), xa), _mm512_sub_pd(c(PIO4LO), ya));
            let x0 = _mm512_mask_blend_pd(big, y0, xb);
            let y = _mm512_mask_blend_pd(big, y1, _mm512_setzero_pd());
            let z = _mm512_mul_pd(x0, x0);
            let w = _mm512_mul_pd(z, z);
            let mut rr = c(T[11]);
            for kk in [9, 7, 5, 3, 1] {
                rr = _mm512_add_pd(c(T[kk]), _mm512_mul_pd(w, rr));
            }
            let mut vv = c(T[12]);
            for kk in [10, 8, 6, 4, 2] {
                vv = _mm512_add_pd(c(T[kk]), _mm512_mul_pd(w, vv));
            }
            let vv = _mm512_mul_pd(z, vv);
            let s = _mm512_mul_pd(z, x0);
            let rr = _mm512_add_pd(
                y,
                _mm512_mul_pd(z, _mm512_add_pd(_mm512_mul_pd(s, _mm512_add_pd(rr, vv)), y)),
            );
            let rr = _mm512_add_pd(rr, _mm512_mul_pd(c(T[0]), s));
            let ww = _mm512_add_pd(x0, rr);
            let iy = _mm512_mask_blend_pd(odd, c(1.0), c(-1.0));
            let sign = _mm512_mask_blend_pd(negative, c(1.0), c(-1.0));
            let num = _mm512_mask_blend_pd(big, c(-1.0), _mm512_mul_pd(ww, ww));
            let den = _mm512_mask_blend_pd(big, ww, _mm512_add_pd(ww, iy));
            let qv = _mm512_div_pd(num, den);
            let far = _mm512_mul_pd(
                sign,
                _mm512_sub_pd(
                    iy,
                    _mm512_mul_pd(c(2.0), _mm512_sub_pd(x0, _mm512_sub_pd(qv, rr))),
                ),
            );
            // -1 / (x + r), with the error of the division corrected.
            let zh = high_word(_mm512_mask_blend_pd(big, ww, c(1.0)));
            let v_ = _mm512_sub_pd(rr, _mm512_sub_pd(zh, x0));
            let tt = high_word(qv);
            let s2 = _mm512_add_pd(c(1.0), _mm512_mul_pd(tt, zh));
            let inverse = _mm512_add_pd(
                tt,
                _mm512_mul_pd(qv, _mm512_add_pd(s2, _mm512_mul_pd(tt, v_))),
            );
            let near = _mm512_mask_blend_pd(odd, ww, inverse);
            let v = _mm512_mask_blend_pd(big, near, far);
            // Tiny lanes: x itself; infinities and NaN: x * 0, NaN.
            let v = _mm512_mask_blend_pd(tiny, v, x);
            let v = _mm512_mask_blend_pd(usable | full, _mm512_mul_pd(x, _mm512_setzero_pd()), v);
            (v, full)
        }
    }

    /// `tan` over a run, lanes beyond [`crate::kernels::math::TRIG_MEDIUM`] by the portable
    /// function with the full reduction.
    ///
    /// # Safety
    /// As for [`exp_f64`].
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    pub(super) unsafe fn tan_f64(a: *const f64, out: *mut f64, n: usize) {
        // SAFETY: the caller's promises; masked lanes are not touched.
        unsafe {
            let mut i = 0;
            while i < n {
                let m: __mmask8 = if n - i >= 8 {
                    0xff
                } else {
                    (1u8 << (n - i)) - 1
                };
                let x = _mm512_maskz_loadu_pd(m, a.add(i));
                let (v, full) = tan_vec(x);
                _mm512_mask_storeu_pd(out.add(i), m, v);
                let mut rest = full & m;
                if rest != 0 {
                    let mut xs = [0.0; 8];
                    _mm512_storeu_pd(xs.as_mut_ptr(), x);
                    while rest != 0 {
                        let j = rest.trailing_zeros() as usize;
                        *out.add(i + j) = crate::kernels::math::tan(xs[j]);
                        rest &= rest - 1;
                    }
                }
                i += 8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Blocks, Op};
    use crate::kernels::math;

    fn ulps(a: f64, b: f64) -> f64 {
        if a == b || (a.is_nan() && b.is_nan()) {
            return 0.0;
        }
        if !a.is_finite() || !b.is_finite() {
            return f64::INFINITY;
        }
        let spacing = |x: f64| {
            let x = x.abs().max(f64::MIN_POSITIVE);
            f64::from_bits(x.to_bits() + 1) - x
        };
        (a - b).abs() / spacing(b)
    }

    fn inputs() -> Vec<f64> {
        let mut x = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            2.0,
            5e-324,
            -5e-324,
            1e-310,
            2.2250738585072014e-308,
            1e-20,
            0.026,
            -0.026,
            0.97,
            1.03,
            22.0,
            709.78,
            710.4,
            710.6,
            -745.2,
            -746.0,
            1024.0,
            -1075.0,
            1e300,
            f64::MAX,
            -f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        // A fixed pseudo-random spread over many binades and signs.
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..20_000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = (s >> 11) as f64 / (1u64 << 53) as f64;
            x.push((u * 1500.0 - 750.0) * if s & 1 == 0 { 1.0 } else { 1e-3 });
            x.push(f64::from_bits(s & !(1 << 63)));
        }
        x
    }

    #[test]
    fn kernels_match_the_portable_functions() {
        // The kernel, the portable function and how far apart they may be, in ULPs.
        type Case = (Op, fn(f64) -> f64, f64);
        let cases: [Case; 18] = [
            (Op::Exp, math::exp, 2.0),
            (Op::Exp2, math::exp2, 2.0),
            (Op::Log, math::log, 2.0),
            (Op::Log2, math::log2, 2.0),
            (Op::Log10, math::log10, 2.0),
            (Op::Sinh, math::sinh, 3.0),
            (Op::Cosh, math::cosh, 2.0),
            (Op::Expm1, math::expm1, 2.5),
            (Op::Log1p, math::log1p, 2.0),
            (Op::Tanh, math::tanh, 2.0),
            (Op::Arcsinh, math::arcsinh, 2.0),
            (Op::Arccosh, math::arccosh, 2.0),
            (Op::Arctanh, math::arctanh, 2.0),
            (Op::Arcsin, math::arcsin, 2.0),
            (Op::Arccos, math::arccos, 2.0),
            (Op::Arctan, math::arctan, 2.0),
            (Op::Cbrt, math::cbrt, 2.0),
            (Op::Tan, math::tan, 2.0),
        ];
        let x = inputs();
        for (op, portable, limit) in cases {
            let Some(block) = f64::block(op) else {
                return; // no AVX-512 here
            };
            let mut out = vec![0.0; x.len()];
            // SAFETY: both hold `x.len()` elements.
            unsafe { block(x.as_ptr(), out.as_mut_ptr(), x.len()) };
            for (&xi, &yi) in x.iter().zip(&out) {
                let want = portable(xi);
                assert!(
                    ulps(yi, want) <= limit,
                    "{op:?}({xi:e}) = {yi:e}, portable {want:e}"
                );
            }
            // Every length up to two vectors, so that the masked tail is exercised, and in place.
            for n in 0..17 {
                let mut buf: Vec<f64> = x[..n].to_vec();
                let mut sep = vec![0.0; n];
                // SAFETY: both hold `n` elements; in place is allowed.
                unsafe {
                    block(buf.as_ptr(), sep.as_mut_ptr(), n);
                    block(buf.as_ptr(), buf.as_mut_ptr(), n);
                }
                for k in 0..n {
                    assert!(
                        buf[k].to_bits() == sep[k].to_bits() || buf[k].is_nan() && sep[k].is_nan()
                    );
                    assert!(ulps(sep[k], out[k]) == 0.0);
                }
            }
        }
    }

    #[test]
    #[allow(clippy::type_complexity)]
    fn kernels_of_f32_match_the_portable_functions() {
        let x: Vec<f32> = inputs().iter().map(|&x| x as f32).collect();
        let near = |got: f32, want: f32| {
            got.to_bits().abs_diff(want.to_bits()) <= 1 || got.is_nan() && want.is_nan()
        };
        let ops: [(Op, fn(f32) -> f32); 14] = [
            (Op::Cbrt, math::Vector::cbrt_vector),
            (Op::Arctan, math::Vector::arctan_vector),
            (Op::Arcsin, math::Vector::arcsin_vector),
            (Op::Arccos, math::Vector::arccos_vector),
            (Op::Arcsinh, math::Vector::arcsinh_vector),
            (Op::Arccosh, math::Vector::arccosh_vector),
            (Op::Arctanh, math::Vector::arctanh_vector),
            (Op::Exp2, math::Vector::exp2_vector),
            (Op::Log2, math::Vector::log2_vector),
            (Op::Log10, math::Vector::log10_vector),
            (Op::Sinh, math::Vector::sinh_vector),
            (Op::Cosh, math::Vector::cosh_vector),
            (Op::Expm1, math::Vector::expm1_vector),
            (Op::Log1p, math::Vector::log1p_vector),
        ];
        let mut out = vec![0f32; x.len()];
        for (op, f) in ops {
            let Some(block) = f32::block(op) else {
                return; // no AVX-512 here
            };
            // SAFETY: both hold `x.len()` elements.
            unsafe { block(x.as_ptr(), out.as_mut_ptr(), x.len()) };
            for (&x, &got) in x.iter().zip(&out) {
                assert!(
                    near(got, f(x)),
                    "{op:?}({x:e}) = {got:e}, portable {:e}",
                    f(x)
                );
            }
        }
        let y: Vec<f32> = x.iter().rev().copied().collect();
        let pairs: [(Option<super::Pair<f32>>, fn(f32, f32) -> f32); 2] = [
            (super::arctan2_block(), math::arctan2_f32),
            (super::power_block(), f32::powf),
        ];
        for (block, f) in pairs {
            for (sx, sy) in [(1, 1), (0, 1), (1, 0)] {
                // SAFETY: all hold `x.len()` elements.
                unsafe {
                    block.unwrap()(x.as_ptr(), sx, y.as_ptr(), sy, out.as_mut_ptr(), x.len());
                }
                for k in 0..x.len() {
                    let (x, y) = (x[k * sx], y[k * sy]);
                    assert!(near(out[k], f(x, y)), "f({x:e}, {y:e}) = {:e}", out[k]);
                }
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn arctan2_matches_the_portable_function() {
        let Some(block) = super::arctan2_block::<f64>() else {
            return; // no AVX-512 here
        };
        let x = inputs();
        let y: Vec<f64> = x.iter().rev().copied().collect();
        let mut out = vec![0.0; x.len()];
        // SAFETY: all hold `x.len()` elements.
        unsafe { block(y.as_ptr(), 1, x.as_ptr(), 1, out.as_mut_ptr(), x.len()) };
        for k in 0..x.len() {
            let want = math::arctan2(y[k], x[k]);
            assert!(
                ulps(out[k], want) <= 2.0,
                "atan2({:e}, {:e}) = {:e}, portable {want:e}",
                y[k],
                x[k],
                out[k]
            );
        }
        // One y for all, and one x for all.
        for (sy, sx) in [(0, 1), (1, 0)] {
            unsafe { block(y.as_ptr(), sy, x.as_ptr(), sx, out.as_mut_ptr(), x.len()) };
            for k in 0..x.len() {
                let want = math::arctan2(y[k * sy], x[k * sx]);
                assert!(ulps(out[k], want) <= 2.0);
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn power_matches_powf() {
        let Some(block) = super::power_block::<f64>() else {
            return; // no AVX-512 here
        };
        let x = inputs();
        let mut ys = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            2.0,
            -2.0,
            3.0,
            0.5,
            -0.5,
            1.5,
            7.0,
            1e-3,
            100.0,
            -100.0,
            1e10,
            1e300,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        let mut s = 0x2545_f491_4f6c_dd1du64;
        for _ in 0..40 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = (s >> 11) as f64 / (1u64 << 53) as f64;
            ys.push((u * 40.0 - 20.0) * if s & 1 == 0 { 1.0 } else { 30.0 });
        }
        let (mut worst, mut off) = (0.0f64, 0usize);
        for &y in &ys {
            let yv = vec![y; x.len()];
            let mut out = vec![0.0; x.len()];
            let mut out2 = vec![0.0; x.len()];
            // SAFETY: all hold `x.len()` elements; a step of 0 reads one.
            unsafe {
                block(x.as_ptr(), 1, yv.as_ptr(), 1, out.as_mut_ptr(), x.len());
                block(x.as_ptr(), 1, &y, 0, out2.as_mut_ptr(), x.len());
            }
            for ((&xi, &zi), &zi2) in x.iter().zip(&out).zip(&out2) {
                let want = xi.powf(y);
                let d = ulps(zi, want);
                assert!(d <= 1.0, "{xi:e} ** {y:e} = {zi:e}, powf {want:e}");
                // A scalar exponent of 2, 1, -1 or 0.5 takes NumPy's shortcuts instead, correctly
                // rounded where `powf` may not be.
                let shortcut = [2.0, 1.0, -1.0, 0.5].contains(&y);
                assert!(
                    ulps(zi2, want) <= 1.0,
                    "{xi:e} ** {y:e} = {zi2:e}, powf {want:e}"
                );
                assert!(shortcut || zi.to_bits() == zi2.to_bits() || zi.is_nan() && zi2.is_nan());
                worst = worst.max(d);
                off += usize::from(d > 0.0);
            }
        }
        // Every tail length, a scalar base, and in place.
        for n in 0..17 {
            let mut buf: Vec<f64> = x[..n].to_vec();
            let mut sep = vec![0.0; n];
            let y = 2.5;
            // SAFETY: both hold `n` elements; in place is allowed.
            unsafe {
                block(&y, 0, buf.as_ptr(), 1, sep.as_mut_ptr(), n);
                block(&y, 0, buf.as_ptr(), 1, buf.as_mut_ptr(), n);
            }
            for k in 0..n {
                assert!(buf[k].to_bits() == sep[k].to_bits() || buf[k].is_nan() && sep[k].is_nan());
            }
        }
        println!("power: worst {worst} ULP from powf, {off} results differ");
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn dots_match_the_portable_sums_bit_for_bit() {
        let x = inputs();
        let f: Vec<f64> = x
            .iter()
            .filter(|v| v.is_finite())
            .map(|v| (v.abs() % 3.0) - 1.5)
            .collect();
        let g: Vec<f64> = f.iter().rev().copied().collect();
        for n in [0, 1, 7, 31, 32, 33, 100, 1000, 40_001] {
            let (a, b) = (&f[..n], &g[..n]);
            let Some(fast) = (unsafe { super::dot_f64(a.as_ptr(), b.as_ptr(), n) }) else {
                return;
            };
            let mut acc = [0.0f64; 32];
            let whole = n / 32 * 32;
            for i in (0..whole).step_by(32) {
                for j in 0..32 {
                    acc[j] += a[i + j] * b[i + j];
                }
            }
            let mut w = 32;
            while w > 1 {
                w /= 2;
                for j in 0..w {
                    acc[j] += acc[j + w];
                }
            }
            let slow = (whole..n).fold(acc[0], |s, i| s + a[i] * b[i]);
            assert_eq!(fast.to_bits(), slow.to_bits(), "n = {n}");
            let (a32, b32): (Vec<f32>, Vec<f32>) =
                a.iter().zip(b).map(|(&p, &q)| (p as f32, q as f32)).unzip();
            let fast = unsafe { super::dot_f32(a32.as_ptr(), b32.as_ptr(), n) }.unwrap();
            let mut acc = [0.0f32; 32];
            for i in (0..whole).step_by(32) {
                for j in 0..32 {
                    acc[j] += a32[i + j] * b32[i + j];
                }
            }
            let mut w = 32;
            while w > 1 {
                w /= 2;
                for j in 0..w {
                    acc[j] += acc[j + w];
                }
            }
            let slow = (whole..n).fold(acc[0], |s, i| s + a32[i] * b32[i]);
            assert_eq!(fast.to_bits(), slow.to_bits(), "f32 n = {n}");
        }
    }
}
