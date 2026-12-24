//! The other 64-bit bit generators of `numpy.random`: `PCG64DXSM`, `Philox` and `SFC64`.
//!
//! Ported from NumPy's `pcg64.h`, `philox.h` and `sfc64.h` (MIT; `philox.h` is
//! BSD-3-Clause; see THIRD_PARTY.md), after O'Neill's PCG, the Random123
//! library and Doty-Humphrey's PractRand.

#![forbid(unsafe_code)]

use crate::random::{PCG_JUMP, PCG_MULT, SeedSequence, pcg_advance};

/// NumPy's `PCG64DXSM`: PCG with a cheaper multiplier and the DXSM output, which reads the state
/// before it steps.
///
/// ```
/// use numers::random::Pcg64Dxsm;
/// // np.random.PCG64DXSM(42).random_raw()
/// assert_eq!(Pcg64Dxsm::from_u64(42).next_u64(), 12329818062196000797);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pcg64Dxsm {
    pub state: u128,
    pub inc: u128,
    pub has_uint32: bool,
    pub uinteger: u32,
    pub seed_seq: SeedSequence,
}

const CHEAP_MULT: u64 = 0xda94_2042_e4dd_58b5;

impl Pcg64Dxsm {
    /// `numpy.random.PCG64DXSM(seed_seq)`.
    pub fn from_seed_sequence(seed_seq: SeedSequence) -> Self {
        let s = seed_seq.generate_state_u64(4);
        let wide = |hi: u64, lo: u64| (u128::from(hi) << 64) | u128::from(lo);
        let inc = (wide(s[2], s[3]) << 1) | 1;
        let state = inc.wrapping_add(wide(s[0], s[1]));
        Self {
            // NumPy seeds with the step of PCG64.
            state: state.wrapping_mul(PCG_MULT).wrapping_add(inc),
            inc,
            has_uint32: false,
            uinteger: 0,
            seed_seq,
        }
    }

    /// The next 64 random bits.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut hi = (self.state >> 64) as u64;
        hi ^= hi >> 32;
        hi = hi.wrapping_mul(CHEAP_MULT);
        hi ^= hi >> 48;
        hi = hi.wrapping_mul(self.state as u64 | 1);
        self.state = (self.state.wrapping_mul(CHEAP_MULT.into())).wrapping_add(self.inc);
        hi
    }

    /// Steps `delta` draws ahead.
    pub fn advance(&mut self, delta: u128) {
        self.state = pcg_advance(self.state, self.inc, CHEAP_MULT.into(), delta);
        (self.has_uint32, self.uinteger) = (false, 0);
    }

    /// `PCG64DXSM.jumped(jumps)`: a copy advanced by `jumps` times about `2**128 * 0.618`.
    pub fn jumped(&self, jumps: u128) -> Self {
        let mut next = self.clone();
        next.advance(PCG_JUMP.wrapping_mul(jumps));
        next
    }
}

/// NumPy's `SFC64`, a small fast chaotic generator: three words of state and a counter.
///
/// ```
/// use numers::random::Sfc64;
/// // np.random.SFC64(42).random_raw()
/// assert_eq!(Sfc64::from_u64(42).next_u64(), 9775594601838723485);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sfc64 {
    pub state: [u64; 4],
    pub has_uint32: bool,
    pub uinteger: u32,
    pub seed_seq: SeedSequence,
}

impl Sfc64 {
    /// `numpy.random.SFC64(seed_seq)`.
    pub fn from_seed_sequence(seed_seq: SeedSequence) -> Self {
        let s = seed_seq.generate_state_u64(3);
        let mut rng = Self {
            state: [s[0], s[1], s[2], 1],
            has_uint32: false,
            uinteger: 0,
            seed_seq,
        };
        for _ in 0..12 {
            rng.next_u64();
        }
        rng
    }

    /// The next 64 random bits.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let [a, b, c, count] = self.state;
        let out = a.wrapping_add(b).wrapping_add(count);
        self.state = [
            b ^ (b >> 11),
            c.wrapping_add(c << 3),
            c.rotate_left(24).wrapping_add(out),
            count.wrapping_add(1),
        ];
        out
    }
}

/// NumPy's `Philox` (4 words of 64 bits, 10 rounds): a block cipher of a 256-bit counter, so any
/// point of the stream is reached at once.
///
/// ```
/// use numers::random::Philox;
/// // np.random.Philox(key=0, counter=0).random_raw()
/// assert_eq!(Philox::new([0; 4], [0; 2]).next_u64(), 213000021201967259);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Philox {
    /// The counter, the least significant word first.
    pub counter: [u64; 4],
    pub key: [u64; 2],
    /// The outputs for `counter`; those from `buffer_pos` on are still to be drawn.
    pub buffer: [u64; 4],
    pub buffer_pos: usize,
    pub has_uint32: bool,
    pub uinteger: u32,
    /// What it was seeded from; `None` if made of a key.
    pub seed_seq: Option<SeedSequence>,
}

impl Philox {
    /// `numpy.random.Philox(counter=counter, key=key)`.
    pub fn new(counter: [u64; 4], key: [u64; 2]) -> Self {
        Self {
            counter,
            key,
            buffer: [0; 4],
            buffer_pos: 4,
            has_uint32: false,
            uinteger: 0,
            seed_seq: None,
        }
    }

    /// `numpy.random.Philox(seed_seq)`.
    pub fn from_seed_sequence(seed_seq: SeedSequence) -> Self {
        let s = seed_seq.generate_state_u64(2);
        Self {
            seed_seq: Some(seed_seq),
            ..Self::new([0; 4], [s[0], s[1]])
        }
    }

    /// Ten rounds of the cipher.
    fn block(mut c: [u64; 4], mut k: [u64; 2]) -> [u64; 4] {
        for _ in 0..10 {
            let a = u128::from(c[0]) * 0xd2e7_470e_e14c_6c93;
            let b = u128::from(c[2]) * 0xca5a_8263_9512_1157;
            c = [
                (b >> 64) as u64 ^ c[1] ^ k[0],
                b as u64,
                (a >> 64) as u64 ^ c[3] ^ k[1],
                a as u64,
            ];
            k[0] = k[0].wrapping_add(0x9e37_79b9_7f4a_7c15);
            k[1] = k[1].wrapping_add(0xbb67_ae85_84ca_a73b);
        }
        c
    }

    /// Adds a 256-bit number to the counter, modulo `2**256`.
    fn count(&mut self, delta: [u64; 4]) {
        let mut carry = false;
        for (c, d) in self.counter.iter_mut().zip(delta) {
            let (sum, over) = c.overflowing_add(d);
            let (sum, again) = sum.overflowing_add(carry.into());
            (*c, carry) = (sum, over || again);
        }
    }

    /// The next 64 random bits.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        if self.buffer_pos >= 4 {
            self.count([1, 0, 0, 0]);
            self.buffer = Self::block(self.counter, self.key);
            self.buffer_pos = 0;
        }
        self.buffer_pos += 1;
        self.buffer[self.buffer_pos - 1]
    }

    /// Adds `delta` (the least significant word first) to the counter; one step of it is 4 draws.
    pub fn advance(&mut self, delta: [u64; 4]) {
        self.count(delta);
        (self.buffer, self.buffer_pos) = ([0; 4], 4);
        (self.has_uint32, self.uinteger) = (false, 0);
    }

    /// `Philox.jumped(jumps)`: a copy with `jumps * 2**128` added to the counter.
    pub fn jumped(&self, jumps: u128) -> Self {
        let mut next = self.clone();
        next.advance([0, 0, jumps as u64, (jumps >> 64) as u64]);
        next
    }
}

/// What generators of 64 bits at a time share: halves are drawn low first, the high one is kept.
macro_rules! draws_64 {
    ($($t:ty),*) => {$(
        impl $t {
            /// Seeded by `SeedSequence(seed)`, as in NumPy.
            pub fn from_u64(seed: u64) -> Self {
                Self::from_seed_sequence(SeedSequence::from_u64(seed))
            }

            /// The next 32 random bits; of every 64 the low half comes first.
            #[inline]
            pub fn next_u32(&mut self) -> u32 {
                if self.has_uint32 {
                    self.has_uint32 = false;
                    return self.uinteger;
                }
                let v = self.next_u64();
                (self.has_uint32, self.uinteger) = (true, (v >> 32) as u32);
                v as u32
            }

            /// `[0.0, 1.0)` with 53 bits.
            #[inline]
            pub fn next_f64(&mut self) -> f64 {
                (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
            }

            #[inline]
            pub(crate) fn next_raw(&mut self) -> u64 {
                self.next_u64()
            }
        }
    )*};
}
draws_64!(Pcg64Dxsm, Sfc64, Philox);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Generator;

    #[test]
    fn streams_are_numpys() {
        let mut r = Pcg64Dxsm::from_u64(42);
        assert_eq!(
            [r.next_u64(), r.next_u64(), r.next_u64()],
            [
                12329818062196000797,
                125530269004142706,
                12137922674892001441
            ]
        );
        let mut r = Sfc64::from_u64(42);
        assert_eq!(
            [r.next_u64(), r.next_u64(), r.next_u64()],
            [
                9775594601838723485,
                6977463094773878866,
                17439770048677797496
            ]
        );
        let mut r = Philox::from_u64(42);
        let v: Vec<_> = (0..6).map(|_| r.next_u64()).collect();
        assert_eq!(
            v[3..],
            [
                16123152800351476682,
                3138981475030020977,
                9349039075912046124
            ]
        );
        assert_eq!((r.counter, r.buffer_pos), ([2, 0, 0, 0], 2));
    }

    #[test]
    fn jumps_are_numpys() {
        assert_eq!(
            Pcg64Dxsm::from_u64(42).jumped(3).next_u64(),
            6779012181160038566
        );
        assert_eq!(
            Philox::from_u64(42).jumped(3).next_u64(),
            10102939108210397106
        );
        let mut r = Philox::from_u64(1);
        r.advance([u64::MAX; 4]);
        assert_eq!(r.counter, [u64::MAX; 4]);
        r.advance([6, 0, 0, 0]);
        assert_eq!(r.counter, [5, 0, 0, 0]);
    }

    #[test]
    fn generators_draw_from_them() {
        let normal = |mut g: Generator| (g.rng.next_f64(), g.standard_normal_f64());
        assert_eq!(
            normal(Generator::new(Pcg64Dxsm::from_u64(7))),
            (0.09710597727685988, -0.8307763267253886)
        );
        assert_eq!(
            normal(Generator::new(Sfc64::from_u64(7))),
            (0.04386058169831253, 1.3825362281288547)
        );
        let mut g = Generator::new(Philox::from_u64(7));
        assert_eq!(normal(g.clone()), (0.46881748695593284, 0.8484195143593849));
        assert_eq!(g.spawn(2).len(), 2);
    }
}
