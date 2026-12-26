//! The functions of [`f128`]: powers, exponentials, logarithms and trigonometry, and the exact
//! ones (`fmod`, `ldexp`, ...).
//!
//! They compute on [`Wide`] numbers of 192 bits. That leaves 79 bits more than a float128 has, so
//! the errors of a function's steps never show, and a result is the float128 nearest to the true
//! value: only one all but halfway between two may go to the other.

#![forbid(unsafe_code)]

use crate::quad::f128;

/// `±m * 2^exp`, where `m` is a whole number of 192 bits (the lowest limb first) with its highest
/// bit set, or zero. Operations round towards zero.
#[derive(Clone, Copy)]
struct Wide {
    neg: bool,
    exp: i32,
    m: [u64; 3],
}

/// `ln(2)`.
const LN_2: Wide = Wide {
    neg: false,
    exp: -192,
    m: [0x40f343267298b62e, 0xc9e3b39803f2f6af, 0xb17217f7d1cf79ab],
};

/// `ln(10)`.
const LN_10: Wide = Wide {
    neg: false,
    exp: -190,
    m: [0xe28fecf9da5df90f, 0xea56d62b82d30a28, 0x935d8dddaaa8ac16],
};

/// `pi / 2`.
const FRAC_PI_2: Wide = Wide {
    neg: false,
    exp: -191,
    m: [0x29024e088a67cc74, 0xc4c6628b80dc1cd1, 0xc90fdaa22168c234],
};

/// The bits of `2 / pi` after the point, the first ones first: enough for the largest float128.
#[rustfmt::skip]
static TWO_OVER_PI: [u64; 264] = [
    0xa2f9836e4e441529, 0xfc2757d1f534ddc0, 0xdb6295993c439041, 0xfe5163abdebbc561,
    0xb7246e3a424dd2e0, 0x06492eea09d1921c, 0xfe1deb1cb129a73e, 0xe88235f52ebb4484,
    0xe99c7026b45f7e41, 0x3991d639835339f4, 0x9c845f8bbdf9283b, 0x1ff897ffde05980f,
    0xef2f118b5a0a6d1f, 0x6d367ecf27cb09b7, 0x4f463f669e5fea2d, 0x7527bac7ebe5f17b,
    0x3d0739f78a5292ea, 0x6bfb5fb11f8d5d08, 0x56033046fc7b6bab, 0xf0cfbc209af4361d,
    0xa9e391615ee61b08, 0x6599855f14a06840, 0x8dffd8804d732731, 0x06061556ca73a8c9,
    0x60e27bc08c6b47c4, 0x19c367cddce8092a, 0x8359c4768b961ca6, 0xddaf44d15719053e,
    0xa5ff07053f7e33e8, 0x32c2de4f98327dbb, 0xc33d26ef6b1e5ef8, 0x9f3a1f35caf27f1d,
    0x87f121907c7c246a, 0xfa6ed5772d30433b, 0x15c614b59d19c3c2, 0xc4ad414d2c5d000c,
    0x467d862d71e39ac6, 0x9b0062337cd2b497, 0xa7b4d55537f63ed7, 0x1810a3fc764d2a9d,
    0x64abd770f87c6357, 0xb07ae715175649c0, 0xd9d63b3884a7cb23, 0x24778ad623545ab9,
    0x1f001b0af1dfce19, 0xff319f6a1e666157, 0x9947fbacd87f7eb7, 0x652289e83260bfe6,
    0xcdc4ef09366cd43f, 0x5dd7de16de3b5892, 0x9bde2822d2e88628, 0x4d58e232cac616e3,
    0x08cb7de050c017a7, 0x1df35be01834132e, 0x6212830148835b8e, 0xf57fb0adf2e91e43,
    0x4a48d36710d8ddaa, 0x425faece616aa428, 0x0ab499d3f2a6067f, 0x775c83c2a3883c61,
    0x78738a5a8cafbdd7, 0x6f63a62dcbbff4ef, 0x818d67c12645ca55, 0x36d9cad2a8288d61,
    0xc277c9121426049b, 0x4612c459c444c5c8, 0x91b24df31700ad43, 0xd4e5492910d5fdfc,
    0xbe00cc941eeece70, 0xf53e1380f1ecc3e7, 0xb328f8c79405933e, 0x71c1b3092ef3450b,
    0x9c12887b20ab9fb5, 0x2ec292472f327b6d, 0x550c90a7721fe76b, 0x96cb314a1679e279,
    0x4189dff49794e884, 0xe6e29731996bed88, 0x365f5f0efdbbb49a, 0x486ca46742727132,
    0x5d8db8159f09e5bc, 0x25318d3974f71c05, 0x30010c0d68084b58, 0xee2c90aa4702e774,
    0x24d6bda67df77248, 0x6eef169fa6948ef6, 0x91b45153d1f20acf, 0x3398207e4bf56863,
    0xb25f3edd035d407f, 0x8985295255c06437, 0x10d86d324832754c, 0x5bd4714e6e5445c1,
    0x090b69f52ad56614, 0x9d072750045ddb3b, 0xb4c576ea17f9877d, 0x6b49ba271d296996,
    0xacccc65414ad6ae2, 0x9089d98850722cbe, 0xa4049407777030f3, 0x27fc00a871ea49c2,
    0x663de06483dd9797, 0x3fa3fd94438c860d, 0xde41319d39928c70, 0xdde7b7173bdf082b,
    0x3715a0805c93805a, 0x921110d8e80faf80, 0x6c4bffdb0f903876, 0x185915a562bbcb61,
    0xb989c7bd401004f2, 0xd2277549f6b6ebbb, 0x22dbaa140a2f2689, 0x768364333b091a94,
    0x0eaa3a51c2a31dae, 0xedaf12265c4dc26d, 0x9c7a2d9756c0833f, 0x03f6f0098c402b99,
    0x316d07b43915200c, 0x5bc3d8c492f54bad, 0xc6a5ca4ecd37a736, 0xa9e69492ab6842dd,
    0xde6319ef8c76528b, 0x6837dbfcaba1ae31, 0x15dfa1ae00dafb0c, 0x664d64b705ed3065,
    0x29bf56573aff47b9, 0xf96af3be75df9328, 0x3080abf68c6615cb, 0x040622fa1de4d9a4,
    0xb33d8f1b5709cd36, 0xe9424ea4be13b523, 0x331aaaf0a8654fa5, 0xc1d20f3f0bcd785b,
    0x76f923048b7b7217, 0x8953a6c6e26e6f00, 0xebef584a9bb7dac4, 0xba66aacfcf761d02,
    0xd12df1b1c1998c77, 0xadc3da4886a05df7, 0xf480c62ff0ac9aec, 0xddbc5c3f6dded01f,
    0xc790b6db2a3a25a3, 0x9aaf009353ad0457, 0xb6b42d297e804ba7, 0x07da0eaa76a1597b,
    0x2a12162db7dcfde5, 0xfafedb89fdbe896c, 0x76e4fca90670803e, 0x156e85ff87fd073e,
    0x2833676186182aea, 0xbd4dafe7b36e6d8f, 0x3967955bbf3148d7, 0x8416df30432dc735,
    0x6125ce70c9b8cb30, 0xfd6cbfa200a4e46c, 0x05a0dd5a476f21d2, 0x1262845cb9496170,
    0xe0566b0152993755, 0x50b7d51ec4f1335f, 0x6e13e4305da92e85, 0xc3b21d3632a1a4b7,
    0x08d4b1ea21f716e4, 0x698f77ff2780030c, 0x2d408da0cd4f99a5, 0x20d3a2b30a5d2f42,
    0xf9b4cbda11d0be7d, 0xc1db9bbd17ab81a2, 0xca5c6a0817552e55, 0x0027f0147f8607e1,
    0x640b148d4196debe, 0x872afddab6256b34, 0x897bfef3059ebfb9, 0x4f6a68a82a4a5ac4,
    0x4fbcf82d985ad795, 0xc7f48d4d0da63a20, 0x5f57a4b13f149538, 0x800120cc86dd71b6,
    0xdec9f560bf11654d, 0x6b0701acb08cd0c0, 0xb24855510efb1ec3, 0x72953b06a33540c0,
    0x7bdc06cc45e0fa29, 0x4ec8cad641f3e8de, 0x647cd8649b31bed9, 0xc397a4d45877c5e3,
    0x6913daf03c3aba46, 0x18465f7555f5bdd2, 0xc6926e5d2eaced44, 0x0e423e1c87c461e9,
    0xfd29f3d6e7ca7c22, 0x35916fc5e0088dd7, 0xffe26a6ec6fdb0c1, 0x0893745d7cb2ad6b,
    0x9d6ecd7b723e6a11, 0xc6a9cff7df7329ba, 0xc9b55100b70db2e2, 0x24ba74607de58ad8,
    0x742c150d0c188194, 0x667e162901767a9f, 0xbefdfdef4556367e, 0xd913d9ecb9ba8bfc,
    0x97c427a831c36ef1, 0x36c59456a8d8b5a8, 0xb40ecccf2d891234, 0x576f89562ce3ce99,
    0xb920d6aa5e6b9c2a, 0x3ecc5f114a0bfdfb, 0xf4e16d3b8e2c86e2, 0x84d4e9a9b4fcd1ee,
    0xefc9352e61392f44, 0x2138c8d91b0afc81, 0x6a4afbd81c2f84b4, 0x538c994ecc2254dc,
    0x552ad6c6c096190b, 0xb8701a649569605a, 0x26ee523f0f117f11, 0xb5f4f5cbfc2dbc34,
    0xeebc34cc5de8605e, 0xdd9b8e67ef3392b8, 0x17c99b5861bc57e1, 0xc68351103ed84871,
    0xdddd1c2da118af46, 0x2c21d7f359987ad9, 0xc0549efa864ffc06, 0x56ae79e536228922,
    0xad38dc9367aae855, 0x3826829be7caa40d, 0x51b133990ed7a948, 0x0569f0b265a7887f,
    0x974c8836d1f9b392, 0x214a827b21cf98dc, 0x9f405547dc3a74e1, 0x42eb67df9dfe5fd4,
    0x5ea4677b7aacbaa2, 0xf65523882b55ba41, 0x086e59862a218347, 0x39e6e389d49ee540,
    0xfb49e956ffca0f1c, 0x8a59c52bfa94c5c1, 0xd3cfc50fae5adb86, 0xc5476243853b8621,
    0x94792c8761107b4c, 0x2a1a2c8012bf4390, 0x2688893c78e4c4a8, 0x7bdbe5c23ac4eaf4,
    0x268a67f7bf920d2b, 0xa365b1933d0b7cbd, 0xdc51a463dd27dde1, 0x6919949a9529a828,
    0xce68b4ed09209f44, 0xca984e638270237c, 0x7e32b90f8ef5a7e7, 0x561408f1212a9db5,
    0x4d7e6f5119a5abf9, 0xb5d6df8261dd9602, 0x36169f3ac4a1a283, 0x6ded727a8d39a9b8,
    0x825c326b5b2746ed, 0x34007700d255f4fc, 0x4d59018071e0e13f, 0x89b295f364a8f1ae,
    0xa74b38fc4ceab2bb, 0x47270babc3a734ba, 0x6052dd34f8563aeb, 0x7e8a31bb365895b7,
];

const fn wide(n: u64) -> Wide {
    let up = n.leading_zeros();
    match n {
        0 => Wide {
            neg: false,
            exp: 0,
            m: [0; 3],
        },
        _ => Wide {
            neg: false,
            exp: -128 - up as i32,
            m: [0, 0, n << up],
        },
    }
}

const ONE: Wide = wide(1);

impl Wide {
    /// Exact, for a finite number.
    fn new(x: f128) -> Wide {
        let (sig, exp) = x.parts();
        if sig == 0 {
            return wide(0);
        }
        let up = sig.leading_zeros();
        let sig = sig << up;
        Wide {
            neg: x.is_sign_negative(),
            exp: exp - up as i32 - 64,
            m: [0, sig as u64, (sig >> 64) as u64],
        }
    }

    /// Exact, for a normal number or zero.
    fn from_f64(x: f64) -> Wide {
        let bits = x.to_bits();
        let man = bits & ((1 << 52) - 1) | 1 << 52;
        if x == 0.0 {
            return wide(0);
        }
        Wide {
            neg: x < 0.0,
            ..wide(man).scale((bits >> 52 & 0x7ff) as i32 - 1075)
        }
    }

    /// The nearest float128.
    fn round(self) -> f128 {
        let high = u128::from(self.m[2]) << 64 | u128::from(self.m[1]);
        let sticky = high & 3 != 0 || self.m[0] != 0;
        crate::quad::round(self.neg, high >> 2, self.exp + 66, sticky)
    }

    fn is_zero(self) -> bool {
        self.m[2] == 0
    }

    /// `n` with `2^n <= |self| < 2^(n + 1)`.
    fn power(self) -> i32 {
        self.exp + 191
    }

    /// `self * 2^n`.
    fn scale(self, n: i32) -> Wide {
        Wide {
            exp: self.exp + n,
            ..self
        }
    }

    /// `self`, or `-self` if `neg`.
    fn signed(self, neg: bool) -> Wide {
        Wide {
            neg: self.neg != neg,
            ..self
        }
    }

    /// The number with the magnitude `(limbs * 2^exp)`, the lowest limb first.
    fn from_limbs(neg: bool, limbs: &[u64], exp: i32) -> Wide {
        let Some(top) = limbs.iter().rposition(|&l| l != 0) else {
            return wide(0);
        };
        let up = limbs[top].leading_zeros();
        let at = |i: isize| usize::try_from(i).map_or(0, |i| limbs[i]);
        let limb = |i: isize| match up {
            0 => at(i),
            _ => at(i) << up | at(i - 1) >> (64 - up),
        };
        let top = top as isize;
        Wide {
            neg,
            exp: exp + 64 * (top as i32 - 2) - up as i32,
            m: [limb(top - 2), limb(top - 1), limb(top)],
        }
    }

    /// Near its size as an `f64`, and the power of two that was taken out.
    fn to_f64(self) -> (f64, i32) {
        let x = (self.m[2] >> 11) as f64 / (1u64 << 52) as f64;
        (if self.neg { -x } else { x }, self.power())
    }

    /// The nearest `f64` of a number of moderate size.
    fn near(self) -> f64 {
        let (x, n) = self.to_f64();
        match n {
            _ if self.is_zero() => 0.0,
            -1000..1000 => x * 2f64.powi(n),
            _ => 0.0,
        }
    }

    fn recip(self) -> Wide {
        let (x, n) = self.to_f64();
        let mut r = Wide::from_f64(1.0 / x).scale(-n);
        for _ in 0..2 {
            r = r + r * (ONE - self * r); // twice as many good bits each time
        }
        r
    }

    fn sqrt(self) -> Wide {
        if self.is_zero() {
            return self;
        }
        let half = self.power().div_euclid(2);
        let a = self.scale(-2 * half);
        let mut r = Wide::from_f64(1.0 / a.near().sqrt());
        for _ in 0..2 {
            r = r + r * (ONE - a * r * r).scale(-1);
        }
        let s = a * r;
        (s + r * (a - s * s).scale(-1)).scale(half)
    }

    fn over(self, n: u64) -> Wide {
        let (mut rest, mut q) = (0u128, [0; 4]);
        for (i, limb) in [0, self.m[0], self.m[1], self.m[2]]
            .into_iter()
            .enumerate()
            .rev()
        {
            let x = rest << 64 | u128::from(limb);
            q[i] = (x / u128::from(n)) as u64;
            rest = x % u128::from(n);
        }
        Wide::from_limbs(self.neg, &q, self.exp - 64)
    }

    /// `e^self - 1`, for `|self| < 0.4`.
    fn small_exp_m1(self) -> Wide {
        let (mut term, mut sum, mut n) = (self, self, 2);
        while !term.is_zero() && term.power() > sum.power() - 192 {
            term = (term * self).over(n);
            sum = sum + term;
            n += 1;
        }
        sum
    }

    /// `e^self`, for `|self| < 2^20`.
    fn exp(self) -> Wide {
        let k = (self.near() * std::f64::consts::LOG2_E).round();
        // An eighth of the rest needs half the terms, and three squares bring it back.
        let r = (self - LN_2 * Wide::from_f64(k)).scale(-3);
        let mut e = r.small_exp_m1();
        for _ in 0..3 {
            e = e.scale(1) + e * e;
        }
        (ONE + e).scale(k as i32)
    }

    fn exp_m1(self) -> Wide {
        if self.is_zero() || self.power() < -2 {
            self.small_exp_m1()
        } else {
            self.exp() - ONE
        }
    }

    /// `(ln(m), k)` with `self = m * 2^k` and `m` within a factor `sqrt(2)` of one; `self > 0`.
    fn ln_parts(self) -> (Wide, i32) {
        let mut k = self.power();
        if self.scale(-k).near() > std::f64::consts::SQRT_2 {
            k += 1;
        }
        let m = self.scale(-k);

        let rest = m - ONE;
        if rest.is_zero() || rest.power() < -45 {
            return (rest.tiny_ln_1p(), k);
        }
        // What `e^guess` leaves of `m` is within 2^-50 of one.
        let guess = Wide::from_f64(m.near().ln());
        let e = m * guess.signed(true).exp() - ONE;
        (guess + e.tiny_ln_1p(), k)
    }

    /// `ln(1 + self)`, for `|self| < 2^-40`.
    fn tiny_ln_1p(self) -> Wide {
        let mut sum = wide(0);
        for n in (1..=5).rev() {
            sum = self * (ONE.over(n) - sum);
        }
        sum
    }

    fn ln(self) -> Wide {
        let (l, k) = self.ln_parts();
        l + LN_2 * Wide::from_f64(k.into())
    }

    /// `ln(1 + self)`, for `self > -1`.
    fn ln_1p(self) -> Wide {
        if self.is_zero() || self.power() < -45 {
            self.tiny_ln_1p()
        } else {
            (ONE + self).ln()
        }
    }

    /// `(sin, cos)` of `|self| < 1`.
    fn small_sin_cos(self) -> (Wide, Wide) {
        let x2 = (self * self).signed(true);
        let series = |first: Wide, mut n: u64| {
            let (mut term, mut sum) = (first, first);
            while !term.is_zero() && term.power() > sum.power() - 192 {
                term = (term * x2).over(n * (n + 1));
                sum = sum + term;
                n += 2;
            }
            sum
        };
        (series(self, 2), series(ONE, 1))
    }

    /// `(sin, cos)`.
    fn sin_cos(self) -> (Wide, Wide) {
        if self.is_zero() || self.power() < -1 {
            return self.small_sin_cos();
        }
        // `|self| * 2/pi` but for a multiple of four: the bits of `2/pi` before word `skip` make
        // only such multiples, those after the eighth word nothing that shows.
        let low = self.exp + 64; // the power of the two high limbs, which hold all of a float128
        let skip = ((low - 2).max(0) / 64) as usize;
        let mut p = [0u64; 12];
        for (i, &a) in self.m.iter().enumerate() {
            let mut carry = 0;
            for j in 0..8 {
                let b = TWO_OVER_PI[skip + 7 - j];
                let t = u128::from(a) * u128::from(b) + u128::from(p[i + j]) + carry;
                p[i + j] = t as u64;
                carry = t >> 64;
            }
            p[i + 8] = carry as u64;
        }
        // `p * 2^-point`.
        let point = (512 + 64 * skip as i32 - self.exp) as usize;
        let bit = |i: usize| p[i / 64] >> (i % 64) & 1;
        let quarter = bit(point) + 2 * bit(point + 1);
        let up = bit(point - 1);
        // The fraction, or what it lacks to the next whole number.
        let mut rest = p;
        rest[point / 64] &= (1 << (point % 64)) - 1;
        rest[point / 64 + 1..].fill(0);
        if up == 1 {
            let mut carry = true;
            for (i, limb) in rest.iter_mut().enumerate().take(point / 64 + 1) {
                (*limb, carry) = (!*limb).overflowing_add(carry.into());
                if i == point / 64 {
                    *limb &= (1 << (point % 64)) - 1;
                }
            }
        }
        let r = Wide::from_limbs(up == 1, &rest, -(point as i32)) * FRAC_PI_2;
        let (s, c) = r.small_sin_cos();
        let (s, c) = match (quarter + up) % 4 {
            0 => (s, c),
            1 => (c, s.signed(true)),
            2 => (s.signed(true), c.signed(true)),
            _ => (c.signed(true), s),
        };
        (s.signed(self.neg), c)
    }

    /// The angle of the point `(x, self)`, for `x` and `self` not both zero.
    fn atan2(self, x: Wide) -> Wide {
        let (y, neg) = (self.signed(self.neg), self.neg);
        let angle = if y.is_zero() || (!x.is_zero() && y.power() < x.power() - 45) {
            let q = y * x.signed(x.neg).recip();
            q - q * q * q.over(3) + (q * q) * (q * q) * q.over(5)
        } else if x.is_zero() || x.power() < y.power() - 45 {
            // The angle that is left to `pi / 2`.
            let rest = x.signed(x.neg).atan2(y);
            return match x.neg {
                true => FRAC_PI_2 + rest,
                false => FRAC_PI_2 - rest,
            }
            .signed(neg);
        } else {
            let (x, n) = (x.signed(x.neg), x.power());
            let (x, y) = (x.scale(-n), y.scale(-n));
            let guess = Wide::from_f64(y.near().atan2(x.near()));
            let (s, c) = guess.first_quarter();
            let q = (y * c - x * s) * (x * c + y * s).recip();
            guess + q - q * q * q.over(3)
        };
        match x.neg {
            true => FRAC_PI_2.scale(1) - angle,
            false => angle,
        }
        .signed(neg)
    }

    /// [`Wide::sin_cos`] of an `f64` between 0 and `pi / 2`, through half of it.
    fn first_quarter(self) -> (Wide, Wide) {
        let (s, c) = self.scale(-1).small_sin_cos();
        ((s * c).scale(1), ONE - (s * s).scale(1))
    }
}

impl std::ops::Add for Wide {
    type Output = Wide;
    fn add(self, other: Wide) -> Wide {
        if self.is_zero() {
            return other;
        }
        if other.is_zero() {
            return self;
        }
        let (a, b) = match (self.exp, self.m[2]) >= (other.exp, other.m[2]) {
            true => (self, other),
            false => (other, self),
        };
        let down = (a.exp - b.exp) as usize;
        if down >= 256 {
            return a;
        }
        let from = [0, b.m[0], b.m[1], b.m[2]];
        let at = |i: usize| from.get(i).copied().unwrap_or(0);
        let shifted = |i: usize| match down % 64 {
            0 => at(i + down / 64),
            n => at(i + down / 64) >> n | at(i + down / 64 + 1) << (64 - n),
        };
        let to = [0, a.m[0], a.m[1], a.m[2], 0];
        let (mut r, mut carry) = ([0u64; 5], 0i128);
        for i in 0..5 {
            let y = i128::from(if i < 4 { shifted(i) } else { 0 });
            let t = i128::from(to[i]) + if a.neg == b.neg { y } else { -y } + carry;
            r[i] = t as u64;
            carry = t >> 64;
        }
        if carry < 0 {
            // `b` was the larger one after all.
            let mut up = true;
            for limb in &mut r {
                (*limb, up) = (!*limb).overflowing_add(up.into());
            }
        }
        Wide::from_limbs(a.neg != (carry < 0), &r, a.exp - 64)
    }
}

impl std::ops::Sub for Wide {
    type Output = Wide;
    #[allow(clippy::suspicious_arithmetic_impl)] // the sum with the sign of `other` turned
    fn sub(self, other: Wide) -> Wide {
        self + other.signed(true)
    }
}

impl std::ops::Mul for Wide {
    type Output = Wide;
    fn mul(self, other: Wide) -> Wide {
        let mut p = [0u64; 6];
        for (i, &a) in self.m.iter().enumerate() {
            let mut carry = 0;
            for (j, &b) in other.m.iter().enumerate() {
                let t = u128::from(a) * u128::from(b) + u128::from(p[i + j]) + carry;
                p[i + j] = t as u64;
                carry = t >> 64;
            }
            p[i + 3] = carry as u64;
        }
        Wide::from_limbs(self.neg != other.neg, &p, self.exp + other.exp)
    }
}

const HALF: f128 = f128::from_bits(0x3ffe << 112);
const ONE_F128: f128 = f128::from_bits(0x3fff << 112);
const ZERO: f128 = f128::from_bits(0);
const SIGN: u128 = 1 << 127;

/// `f` of a finite number that is not zero; NaN, zeros and infinities go to `f64`'s own function,
/// which knows their answers.
fn finite(x: f128, special: fn(f64) -> f64, f: impl FnOnce(Wide) -> Wide) -> f128 {
    if x.is_nan() {
        f128::NAN
    } else if x.is_zero() || x.is_infinite() {
        f128::from_f64(special(x.to_f64()))
    } else {
        f(Wide::new(x)).round()
    }
}

/// `e^x`, where a float128 may have no room for the result.
fn exp_in_range(x: Wide) -> Wide {
    if !x.is_zero() && x.power() >= 14 {
        ONE.scale(if x.neg { -40_000 } else { 40_000 })
    } else {
        x.exp()
    }
}

/// `e^x - 1`, as [`exp_in_range`].
fn exp_m1_in_range(x: Wide) -> Wide {
    if !x.is_zero() && x.power() >= 14 {
        exp_in_range(x) - ONE
    } else {
        x.exp_m1()
    }
}

/// The functions of [`f64`] with the same names, for a float128.
impl f128 {
    /// `e^self`.
    pub fn exp(self) -> Self {
        finite(self, f64::exp, exp_in_range)
    }

    /// `2^self`.
    pub fn exp2(self) -> Self {
        finite(self, f64::exp2, |x| {
            if x.power() >= 15 {
                return exp_in_range(x);
            }
            let whole = self.rint();
            let k = whole.to_f64() as i32;
            (Wide::new(self - whole) * LN_2).exp().scale(k)
        })
    }

    /// `e^self - 1`, exact also near zero.
    pub fn exp_m1(self) -> Self {
        finite(self, f64::exp_m1, exp_m1_in_range)
    }

    /// The natural logarithm; NaN below zero.
    pub fn ln(self) -> Self {
        self.log(|x| x.ln())
    }

    /// The logarithm with base 2.
    pub fn log2(self) -> Self {
        self.log(|x| {
            let (l, k) = x.ln_parts();
            l * LN_2.recip() + Wide::from_f64(k.into())
        })
    }

    /// The logarithm with base 10.
    pub fn log10(self) -> Self {
        self.log(|x| x.ln() * LN_10.recip())
    }

    fn log(self, f: impl FnOnce(Wide) -> Wide) -> Self {
        if self < ZERO {
            return f128::NAN;
        }
        finite(self, f64::ln, f)
    }

    /// `ln(1 + self)`, exact also near zero.
    pub fn ln_1p(self) -> Self {
        if self <= -ONE_F128 {
            return if self == -ONE_F128 {
                -f128::INFINITY
            } else {
                f128::NAN
            };
        }
        finite(self, f64::ln_1p, Wide::ln_1p)
    }

    /// The sine of an angle in radians.
    pub fn sin(self) -> Self {
        finite(self, f64::sin, |x| x.sin_cos().0)
    }

    /// The cosine of an angle in radians.
    pub fn cos(self) -> Self {
        finite(self, f64::cos, |x| x.sin_cos().1)
    }

    /// The tangent of an angle in radians.
    pub fn tan(self) -> Self {
        finite(self, f64::tan, |x| {
            let (s, c) = x.sin_cos();
            s * c.recip()
        })
    }

    /// The angle in `[-pi/2, pi/2]` with this sine; NaN outside of `[-1, 1]`.
    pub fn asin(self) -> Self {
        if self.abs() > ONE_F128 {
            return f128::NAN;
        }
        finite(self, f64::asin, |x| x.atan2(((ONE - x) * (ONE + x)).sqrt()))
    }

    /// The angle in `[0, pi]` with this cosine; NaN outside of `[-1, 1]`.
    pub fn acos(self) -> Self {
        if self.abs() > ONE_F128 {
            return f128::NAN;
        }
        if self.is_zero() {
            return FRAC_PI_2.round();
        }
        if self == ONE_F128 {
            return ZERO;
        }
        finite(self, f64::acos, |x| ((ONE - x) * (ONE + x)).sqrt().atan2(x))
    }

    /// The angle in `[-pi/2, pi/2]` with this tangent.
    pub fn atan(self) -> Self {
        self.atan2(ONE_F128)
    }

    /// The angle of the point `(x, self)`, in `[-pi, pi]`.
    pub fn atan2(self, x: Self) -> Self {
        if self.is_nan() || x.is_nan() {
            return f128::NAN;
        }
        let half_turn = |quarters: u64| (FRAC_PI_2.scale(-1) * wide(quarters)).round();
        let angle = match (self.is_infinite(), x.is_infinite()) {
            (true, true) if x.is_sign_negative() => half_turn(3),
            (true, true) => half_turn(1),
            (true, false) => half_turn(2),
            (false, true) if x.is_sign_negative() => half_turn(4),
            (false, true) => ZERO,
            _ if self.is_zero() && x.is_sign_negative() => half_turn(4),
            _ if self.is_zero() => ZERO,
            _ => Wide::new(self.abs()).atan2(Wide::new(x)).round(),
        };
        angle.copysign(self)
    }

    /// The hyperbolic sine.
    pub fn sinh(self) -> Self {
        finite(self, f64::sinh, |x| {
            let e = exp_m1_in_range(x.signed(x.neg));
            (e + e * (e + ONE).recip()).scale(-1).signed(x.neg)
        })
    }

    /// The hyperbolic cosine.
    pub fn cosh(self) -> Self {
        finite(self, f64::cosh, |x| {
            let e = exp_in_range(x.signed(x.neg));
            (e + e.recip()).scale(-1)
        })
    }

    /// The hyperbolic tangent.
    pub fn tanh(self) -> Self {
        finite(self, f64::tanh, |x| {
            let e = exp_m1_in_range(x.signed(x.neg).scale(1));
            (e * (e + wide(2)).recip()).signed(x.neg)
        })
    }

    /// The inverse of [`f128::sinh`].
    pub fn asinh(self) -> Self {
        finite(self, f64::asinh, |x| {
            let a = x.signed(x.neg);
            let square = a * a;
            let rest = square * (ONE + (ONE + square).sqrt()).recip();
            (a + rest).ln_1p().signed(x.neg)
        })
    }

    /// The inverse of [`f128::cosh`]; NaN below one.
    pub fn acosh(self) -> Self {
        if self < ONE_F128 {
            return f128::NAN;
        }
        finite(self, f64::acosh, |x| {
            let t = x - ONE;
            (t + (t.scale(1) + t * t).sqrt()).ln_1p()
        })
    }

    /// The inverse of [`f128::tanh`]; NaN outside of `[-1, 1]`.
    pub fn atanh(self) -> Self {
        if self.abs() >= ONE_F128 {
            return if self.abs() == ONE_F128 {
                f128::INFINITY.copysign(self)
            } else {
                f128::NAN
            };
        }
        finite(self, f64::atanh, |x| {
            let a = x.signed(x.neg);
            let q = a.scale(1) * (ONE - a).recip();
            q.ln_1p().scale(-1).signed(x.neg)
        })
    }

    /// The cube root.
    pub fn cbrt(self) -> Self {
        finite(self, f64::cbrt, |x| {
            let third = x.power().div_euclid(3);
            let a = x.scale(-3 * third);
            let mut r = Wide::from_f64(a.near().cbrt());
            for _ in 0..2 {
                // Newton's step for `r^3 = a`.
                r = r - (r - a * (r * r).recip()).over(3);
            }
            r.scale(third)
        })
    }

    /// `sqrt(self^2 + other^2)`.
    pub fn hypot(self, other: Self) -> Self {
        if self.is_infinite() || other.is_infinite() {
            return f128::INFINITY;
        }
        if self.is_nan() || other.is_nan() {
            return f128::NAN;
        }
        let (a, b) = (Wide::new(self), Wide::new(other));
        (a * a + b * b).sqrt().round()
    }

    /// `ln(e^self + e^other)`.
    pub fn logaddexp(self, other: Self) -> Self {
        self.log_of_sum(other, Wide::exp, |x| x)
    }

    /// `log2(2^self + 2^other)`.
    pub fn logaddexp2(self, other: Self) -> Self {
        self.log_of_sum(other, |x| (x * LN_2).exp(), |x| x * LN_2.recip())
    }

    fn log_of_sum(self, other: Self, exp: fn(Wide) -> Wide, base: fn(Wide) -> Wide) -> Self {
        if self.is_nan() || other.is_nan() {
            return f128::NAN;
        }
        let (more, less) = match self >= other {
            true => (self, other),
            false => (other, self),
        };
        if more.is_infinite() || less.is_infinite() {
            return more;
        }
        let (more, less) = (Wide::new(more), Wide::new(less));
        let gap = less - more;
        if !gap.is_zero() && gap.power() >= 14 {
            return more.round();
        }
        (more + base(exp(gap).ln_1p())).round()
    }

    /// `self^y`, with the special cases of C's `pow`.
    pub fn powf(self, y: Self) -> Self {
        if y.is_zero() || self == ONE_F128 {
            return ONE_F128;
        }
        if self.is_nan() || y.is_nan() {
            return f128::NAN;
        }
        let whole = y.trunc() == y;
        // From 2^113 on every float128 is even.
        let odd = whole && y.is_finite() && (y * HALF).trunc() != y * HALF;
        let neg = self.is_sign_negative() && odd;
        let of = |large: bool| if large { f128::INFINITY } else { ZERO };
        let r = if self.is_zero() || self.is_infinite() {
            of(self.is_infinite() != y.is_sign_negative())
        } else if y.is_infinite() {
            match self.abs().partial_cmp(&ONE_F128) {
                Some(std::cmp::Ordering::Equal) => ONE_F128,
                o => of((o == Some(std::cmp::Ordering::Greater)) != y.is_sign_negative()),
            }
        } else if self.is_sign_negative() && !whole {
            return f128::NAN;
        } else {
            exp_in_range(Wide::new(self.abs()).ln() * Wide::new(y)).round()
        };
        if neg { -r } else { r }
    }

    /// `self` with the sign of `sign`.
    pub const fn copysign(self, sign: Self) -> Self {
        f128::from_bits(self.to_bits() & !SIGN | sign.to_bits() & SIGN)
    }

    /// The rest of the division by `y` that has the sign of `self` (C's `fmod`), exact.
    pub fn fmod(self, y: Self) -> Self {
        if !self.is_finite() || y.is_nan() || y.is_zero() {
            return f128::NAN;
        }
        if y.is_infinite() || self.abs() < y.abs() {
            return self;
        }
        let ((mut a, ea), (b, eb)) = (self.parts(), y.parts());
        // `ea >= eb`, as `|self| >= |y|`; `a` stays below `b`, which has 15 bits to spare.
        let mut left = ea - eb;
        a %= b;
        while left > 0 && a != 0 {
            let n = left.min(15);
            a = (a << n) % b;
            left -= n;
        }
        crate::quad::round(self.is_sign_negative(), a, eb, false)
    }

    /// Python's `(self // y, self % y)`, as NumPy computes them.
    pub fn div_mod(self, y: Self) -> (Self, Self) {
        let mut rest = self.fmod(y);
        if y.is_zero() {
            return (self / y, rest);
        }
        let mut q = (self - rest) / y;
        if rest.is_zero() {
            rest = ZERO.copysign(y);
        } else if (y < ZERO) != (rest < ZERO) {
            rest = rest + y;
            q = q - ONE_F128;
        }
        if q.is_zero() {
            return (ZERO.copysign(self / y), rest);
        }
        let whole = q.floor();
        let up = q - whole > HALF;
        (if up { whole + ONE_F128 } else { whole }, rest)
    }

    /// `self * 2^n`, rounded once.
    pub fn ldexp(self, n: i64) -> Self {
        if !self.is_finite() || self.is_zero() {
            return self;
        }
        let n = n.clamp(-40_000, 40_000) as i32;
        Wide::new(self).scale(n).round()
    }

    /// `(m, n)` with `self = m * 2^n` and `m` in `[0.5, 1)`; `n` is 0 for zero, NaN and infinity.
    pub fn frexp(self) -> (Self, i32) {
        if !self.is_finite() || self.is_zero() {
            return (self, 0);
        }
        let x = Wide::new(self);
        let n = x.power() + 1;
        (x.scale(-n).round(), n)
    }

    /// The next float128 from `self` towards `to`.
    pub fn nextafter(self, to: Self) -> Self {
        if self.is_nan() || to.is_nan() {
            return f128::NAN;
        }
        if self == to {
            return to;
        }
        if self.is_zero() {
            return f128::from_bits(1).copysign(to);
        }
        let away = (self < to) != self.is_sign_negative();
        f128::from_bits(match away {
            true => self.to_bits() + 1,
            false => self.to_bits() - 1,
        })
    }

    /// The distance to the next float128 away from zero, with the sign of `self`.
    pub fn spacing(self) -> Self {
        if !self.is_finite() {
            return f128::NAN;
        }
        self.nextafter(f128::INFINITY.copysign(self)) - self
    }

    /// An angle in degrees as radians.
    pub fn to_radians(self) -> Self {
        finite(self, |x| x, |x| x * FRAC_PI_2.over(90))
    }

    /// An angle in radians as degrees.
    pub fn to_degrees(self) -> Self {
        finite(self, |x| x, |x| x * FRAC_PI_2.recip() * wide(90))
    }
}
