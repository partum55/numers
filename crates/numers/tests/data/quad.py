"""Writes quad.txt, the exact answers that tests/quad.rs checks numers' float128 against.

Standard library only, with exact rational arithmetic: python quad.py > quad.txt
Fields are separated by tabs; a float128 is its 32 hex digits, `nan` is any NaN.
"""

import math
import random
import struct
import sys
from fractions import Fraction

sys.set_int_max_str_digits(0)  # the smallest float128 has thousands of digits
SIGN = 1 << 127
INF = 0x7FFF << 112
MAX = INF - 1
TINIEST = Fraction(1, 2**16494)


def value(bits):
    """The exact magnitude of finite bits."""
    e, m = (bits >> 112) & 0x7FFF, bits & ((1 << 112) - 1)
    if e:
        m, e = m | 1 << 112, e - 1
    return m * TINIEST * 2**e


def rnd(neg, v):
    """The bits nearest to the magnitude v, ties to even."""
    sign = SIGN if neg else 0
    if v == 0:
        return sign
    e = v.numerator.bit_length() - v.denominator.bit_length()
    if v < Fraction(2) ** e:
        e -= 1
    lsb = max(e - 112, -16494)
    q = v / Fraction(2) ** lsb
    m = math.floor(q)
    if q - m > Fraction(1, 2) or (q - m == Fraction(1, 2) and m & 1):
        m += 1
    return sign | min(((lsb + 16494) << 112) + m, INF)


def nan(x):
    return x & ~SIGN > INF


def inf(x):
    return x & ~SIGN == INF


def zero(x):
    return x & ~SIGN == 0


def neg(x):
    return x >> 127


def signed(x):
    return -value(x & ~SIGN) if neg(x) else value(x)


def add(a, b):
    if nan(a) or nan(b) or (inf(a) and inf(b) and a != b):
        return "nan"
    if inf(a):
        return a
    if inf(b):
        return b
    s = signed(a) + signed(b)
    if s == 0:
        return SIGN if neg(a) and neg(b) else 0
    return rnd(s < 0, abs(s))


def sub(a, b):
    return add(a, b if nan(b) else b ^ SIGN)


def mul(a, b):
    if nan(a) or nan(b) or (inf(a) and zero(b)) or (zero(a) and inf(b)):
        return "nan"
    s = (neg(a) ^ neg(b)) << 127
    if inf(a) or inf(b):
        return s | INF
    return rnd(s, value(a & ~SIGN) * value(b & ~SIGN))


def div(a, b):
    if nan(a) or nan(b) or (inf(a) and inf(b)) or (zero(a) and zero(b)):
        return "nan"
    s = (neg(a) ^ neg(b)) << 127
    if inf(a) or zero(b):
        return s | INF
    if inf(b):
        return s
    return rnd(s, value(a & ~SIGN) / value(b & ~SIGN))


def sqrt(a):
    if zero(a) or a == INF:
        return a
    if nan(a) or neg(a):
        return "nan"
    v = value(a)
    k = max(0, 130 - (v.numerator.bit_length() - v.denominator.bit_length()) // 2)
    scaled = v * 4**k
    r = math.isqrt(math.floor(scaled))
    inexact = Fraction(1, 4) if r * r != scaled else 0
    return rnd(False, (r + inexact) / Fraction(2) ** k)


def whole(a, how):
    """trunc, floor, ceil and rint keep the sign of a zero result."""
    if nan(a):
        return "nan"
    if inf(a) or zero(a):
        return a
    return rnd(neg(a), Fraction(abs(how(signed(a)))))


def toint(a):
    if nan(a) or inf(a):
        return "none"
    n = math.trunc(signed(a))
    return str(n) if -(2**127) < n < 2**127 else "none"


def shortest(x):
    """Rust's `{:e}`: the fewest digits that read back as x, the closest of those."""
    if nan(x):
        return "NaN"
    sign = "-" if neg(x) else ""
    if inf(x):
        return sign + "inf"
    if zero(x):
        return sign + "0e0"
    v = value(x & ~SIGN)
    e = len(str(v.numerator)) - len(str(v.denominator))
    if v < Fraction(10) ** e:
        e -= 1
    for n in range(1, 40):
        scale = Fraction(10) ** (e - n + 1)
        base = math.floor(v / scale)
        near = [c for c in (base, base + 1) if rnd(False, c * scale) == x & ~SIGN]
        if near:
            c = min(near, key=lambda c: (abs(c * scale - v), c & 1))
            digits = str(c)
            exp = e + len(digits) - n
            digits = digits.rstrip("0")
            point = "." + digits[1:] if len(digits) > 1 else ""
            return f"{sign}{digits[0]}{point}e{exp}"
    raise AssertionError(hex(x))


def parse(s):
    low = s.lower().lstrip("+-")
    sign = SIGN if s.startswith("-") else 0
    if low == "nan":
        return "nan"
    if low in ("inf", "infinity"):
        return sign | INF
    mantissa, _, exp = low.partition("e")
    exp = int(exp or 0)
    if exp > 6000:
        return sign | (INF if Fraction(mantissa) else 0)
    if exp < -20000:
        return sign
    return rnd(sign, Fraction(mantissa) * Fraction(10) ** exp)


def to_f64(x):
    if nan(x):
        return "nan"
    if inf(x):
        f = math.inf
    else:
        try:
            f = float(value(x & ~SIGN))
        except OverflowError:
            f = math.inf
    return f"{struct.unpack('>Q', struct.pack('>d', f))[0] | neg(x) << 63:016x}"


def h(x):
    return x if isinstance(x, str) else f"{x:032x}"


rng = random.Random(128)
ONE = 0x3FFF << 112
SPECIAL = [0, 1, 2, 3, (1 << 112) - 1, 1 << 112, (1 << 112) + 1, ONE, ONE + 1, ONE - 1, ONE + (1 << 112),
           MAX, MAX - 1, INF, INF | 1 << 111, rnd(False, Fraction(1, 10)), rnd(False, Fraction(1, 3)),
           rnd(False, Fraction(2) ** -113), rnd(False, Fraction(2) ** -112), rnd(False, Fraction(10) ** 34)]
SPECIAL += [x | SIGN for x in SPECIAL]


def field(e, m):
    return (rng.getrandbits(1) << 127) | (e << 112) | m


def mantissa():
    # Long runs of ones and zeros reach ties and carries that uniform bits never do.
    kind = rng.randrange(4)
    if kind == 0:
        return rng.getrandbits(112)
    if kind == 1:
        return rng.getrandbits(8)
    if kind == 2:
        return ((1 << 112) - 1) ^ rng.getrandbits(8)
    return (1 << rng.randrange(112)) | (1 << rng.randrange(112))


def pair():
    kind = rng.randrange(7)
    if kind == 0:
        return rng.getrandbits(128), rng.getrandbits(128)
    if kind == 1:  # the same size: cancellation
        e = rng.randrange(1, 0x7FFE)
        return field(e, mantissa()), field(e + rng.randrange(2), mantissa())
    if kind == 2:  # overlapping: alignment and ties
        e = rng.randrange(200, 0x7E00)
        return field(e, mantissa()), field(e - rng.randrange(0, 120), mantissa())
    if kind == 3:  # subnormals
        return field(rng.randrange(0, 2), mantissa()), field(rng.randrange(0, 2), mantissa())
    if kind == 4:  # products and quotients at the bottom of the range
        e = rng.randrange(1, 130)
        return field(e, mantissa()), field(0x3FFF + rng.choice([-1, 1]) * rng.randrange(0, 130), mantissa())
    if kind == 5:  # and at the top
        return field(0x7FFE - rng.randrange(0, 4), mantissa()), field(0x3FFF + rng.randrange(-4, 4), mantissa())
    return rng.choice(SPECIAL), rng.choice(SPECIAL + [field(0x3FFF, mantissa())])


def row(*fields):
    print("\t".join(fields))


PAIRS = [(a, b) for a in SPECIAL[:20] for b in SPECIAL[::3]] + [pair() for _ in range(700)]
for name, op in [("add", add), ("sub", sub), ("mul", mul), ("div", div)]:
    for a, b in PAIRS:
        row(name, h(a), h(b), h(op(a, b)))
ONES = SPECIAL + [x for p in [pair() for _ in range(200)] for x in p]
for a in ONES:
    row("sqrt", h(a), h(sqrt(a)))
    row("sqrt", h(a & ~SIGN), h(sqrt(a & ~SIGN)))
HALVES = [rnd(n < 0, abs(Fraction(n, 2))) for n in range(-9, 10) if n] + [SIGN | rnd(False, Fraction(1, 4))]
BIG = [field(rng.randrange(0x3FFF - 3, 0x3FFF + 130), mantissa()) for _ in range(300)]
for a in SPECIAL + HALVES + BIG:
    for name, how in [("trunc", math.trunc), ("floor", math.floor), ("ceil", math.ceil), ("rint", round)]:
        row(name, h(a), h(whole(a, how)))
    row("toint", h(a), toint(a))
for a in ONES[:240]:
    row("print", h(a), shortest(a))
    row("tof64", h(a), to_f64(a))
for _ in range(100):
    a = field(rng.randrange(0x3FFF - 1100, 0x3FFF + 1100), mantissa())
    row("tof64", h(a), to_f64(a))

TEXT = ["0", "-0", "0.0", "1", "-1", "+1", "0.1", ".5", "5.", "100", "1e34", "1E-34", "3.14159265358979323846264338327950288",
        "inf", "-Infinity", "NaN", "1e4932", "1.2e4932", "1e4933", "1e999999999", "-1e-999999999", "0e999999999",
        "6.475175119438025110924438958227646552e-4966", "3.2e-4966", "3.3e-4966", "1e-4940", "9999999999999999999999999999999999999999",
        # Halfway between 1 and the next float128, and a hair to either side.
        "1.00000000000000000000000000000000009629649721936179265279889712924636592690508241076940976199693977832794189453125"]
half = TEXT[-1]
TEXT += [half + "0000001", half[:-1] + "49999999"]
for _ in range(200):
    digits = "".join(rng.choice("0123456789") for _ in range(rng.randrange(1, 45)))
    TEXT.append(f"{rng.choice(['', '-'])}{digits}e{rng.choice([rng.randrange(-60, 60), rng.randrange(-5000, 4950)])}")
for s in TEXT:
    row("parse", s, h(parse(s)))

# The functions, in fixed point with BITS bits after the point, far more than the results show.
BITS = 700


def fixed(v, bits=BITS):
    return v.numerator * 2**bits // v.denominator


def series(x, first, step, bits=BITS):
    """first + first * step(1) + ..., where step(n, t) gives term n from the one before."""
    total, term, n = first, first, 1
    while term not in (0, -1):
        term = step(n, term)
        total += term
        n += 1
    return total


def ln2_():
    third = 2**BITS // 3
    total, power, n = 0, third, 1
    while power:
        total += power // n
        power //= 9
        n += 2
    return 2 * total


def pi_(bits):
    def arctan(n):
        total, power, k = 0, (1 << bits + 64) // n, 1
        while power:
            total += power // k if k % 4 == 1 else -(power // k)
            power //= n * n
            k += 2
        return total
    return 4 * (4 * arctan(5) - arctan(239)) >> 64


LN2, PI = ln2_(), pi_(18000)


def exp_(x):
    """e^x for a fixed-point x, as (fixed point, power of two)."""
    k = x // LN2
    r = (x - k * LN2) >> 16
    e = series(r, 1 << BITS, lambda n, t: (t * r >> BITS) // n)
    for _ in range(16):
        e = e * e >> BITS
    return e, k


def ln_(v):
    """ln of a positive fraction, fixed point."""
    k = v.numerator.bit_length() - v.denominator.bit_length()
    v /= Fraction(2) ** k
    # Square roots bring it near one, where 2 atanh((v-1)/(v+1)) is short.
    x, roots = fixed(v, 2 * BITS), 16
    for _ in range(roots):
        x = math.isqrt(x << 2 * BITS)
    one = 1 << 2 * BITS
    y = ((x - one) << 2 * BITS) // (x + one)
    y2, total, power, n = y * y >> 2 * BITS, 0, y, 1
    while power not in (0, -1):
        total += power // n
        power = power * y2 >> 2 * BITS
        n += 2
    return (total << roots + 1 >> BITS) + k * LN2


def sincos_(v):
    """(sin, cos) of a fraction, fixed point."""
    scaled = fixed(v, 18000)
    q = (2 * scaled + PI // 2) // PI
    r = scaled - q * PI // 2 >> 18000 - BITS
    r2 = r * r >> BITS
    s = series(r, r, lambda n, t: -(t * r2 >> BITS) // (2 * n * (2 * n + 1)))
    c = series(r, 1 << BITS, lambda n, t: -(t * r2 >> BITS) // (2 * n * (2 * n - 1)))
    return [(s, c), (c, -s), (-s, -c), (-c, s)][q % 4]


def arctan_(v):
    """arctan of a positive fraction, fixed point."""
    if v > 1:
        return (PI >> 18001 - BITS) - arctan_(1 / v)
    x = fixed(v, 2 * BITS)
    one = 1 << 2 * BITS
    for _ in range(8):  # arctan(x) = 2 arctan(x / (1 + sqrt(1 + x^2)))
        x = (x << 2 * BITS) // (one + math.isqrt(one * one + x * x))
    x2, total, power, n = x * x >> 2 * BITS, 0, x, 1
    while power not in (0, -1):
        total += power // n
        power = -(power * x2 >> 2 * BITS)
        n += 2
    return total << 8 >> BITS


def out(x, k=0):
    """The bits of a fixed-point x times 2^k."""
    if k > 20000 or k < -20000:
        return INF if k > 0 else 0
    return rnd(x < 0, abs(Fraction(x, 2**BITS)) * Fraction(2) ** k)


def fr(x):
    return Fraction(x, 2**BITS)


def root(v):
    return Fraction(math.isqrt(fixed(v, 4 * BITS)), 2 ** (2 * BITS))


def near(low, high):
    return field(0x3FFF + rng.randrange(low, high), mantissa())


for _ in range(150):
    a = near(-90, 13)
    v = signed(a)
    e, k = exp_(fixed(v))
    up, down = Fraction(e, 2**BITS) * Fraction(2) ** k, Fraction(2**BITS, e) * Fraction(2) ** -k
    row("exp", h(a), h(out(e, k)))
    row("expm1", h(a), h(rnd(v < 0, abs(up - 1))))
    row("sinh", h(a), h(rnd(v < 0, abs(up - down) / 2)))
    row("cosh", h(a), h(rnd(False, (up + down) / 2)))
    row("tanh", h(a), h(rnd(v < 0, abs((up - down) / (up + down)))))
    row("exp2", h(a), h(out(*exp_(fixed(v) * LN2 >> BITS))))
    row("arcsinh", h(a), h(rnd(v < 0, fr(ln_(abs(v) + root(1 + v * v))))))
    row("arctan", h(a), h(rnd(v < 0, fr(arctan_(abs(v))))))
for _ in range(150):
    a = near(-16000, 16000) & ~SIGN if rng.random() < 0.6 else near(-3, 3) & ~SIGN
    if rng.random() < 0.1:
        a = ONE + rng.choice([-1, 1]) * rng.randrange(1, 9)
    v = value(a)
    l = ln_(v)
    row("log", h(a), h(out(l)))
    row("log2", h(a), h(rnd(l < 0, abs(Fraction(l, LN2)))))
    row("log10", h(a), h(rnd(l < 0, abs(Fraction(l, ln_(Fraction(10)))))))
for _ in range(150):
    a = near(-90, 16383) if rng.random() < 0.5 else near(-40, 8)
    s, c = sincos_(signed(a))
    row("sin", h(a), h(out(s)))
    row("cos", h(a), h(out(c)))
    row("tan", h(a), h(rnd((s < 0) != (c < 0), abs(Fraction(s, c)))))
for _ in range(150):
    a = near(-90, 0) if rng.random() < 0.8 else field(0x3FFE, ((1 << 112) - 1) ^ rng.getrandbits(rng.randrange(1, 112)))
    v = signed(a)
    m = abs(v)
    angle = arctan_(m / root(1 - m * m))
    row("arcsin", h(a), h(rnd(v < 0, fr(angle))))
    row("arccos", h(a), h(out((PI >> 18001 - BITS) - (-angle if v < 0 else angle))))
    row("arctanh", h(a), h(rnd(v < 0, fr(ln_((1 + m) / (1 - m))) / 2)))
    row("log1p", h(a), h(rnd(v < 0, abs(fr(ln_(1 + v))))))
    b = near(0, 60) & ~SIGN
    if b != ONE:
        w = value(b)
        row("arccosh", h(b), h(out(ln_(w + root(w * w - 1)))))
for _ in range(150):
    a, b = near(-20, 20), near(-60, 60)
    v, w = signed(a), signed(b)
    angle = arctan_(abs(v / w))
    row("arctan2", h(a), h(b), h(rnd(v < 0, fr((PI >> 18000 - BITS) - angle if w < 0 else angle))))
    row("hypot", h(a), h(b), h(rnd(False, root(v * v + w * w))))
    gap = abs(v - w)
    if gap < 400:
        e, k = exp_(fixed(-gap))
        tail = fr(ln_(1 + Fraction(e, 2**BITS) * Fraction(2) ** k))
    else:
        tail = Fraction(1, 2**400)
    total = max(v, w) + tail
    row("logaddexp", h(a), h(b), h(rnd(total < 0, abs(total))))
    x, y = a & ~SIGN, field(0x3FFF + rng.randrange(-10, 14 - max(0, abs((a >> 112 & 0x7FFF) - 0x3FFF).bit_length() - 1)), mantissa())
    row("power", h(x), h(y), h(out(*exp_(math.floor(ln_(value(x)) * signed(y))))))
    n = rng.randrange(-30, 30)
    row("power", h(a), h(rnd(n < 0, Fraction(abs(n)))), h(rnd(v < 0 and n % 2 == 1, abs(v) ** n)))
    k = near(-16382, 16383)
    cube = value(k & ~SIGN)
    s = max(0, 300 - (cube.numerator.bit_length() - cube.denominator.bit_length()) // 3)
    n = math.floor(cube * 8**s)
    r = 1 << (n.bit_length() + 2) // 3
    while (t := (2 * r + n // (r * r)) // 3) < r:
        r = t
    row("cbrt", h(k), h(rnd(neg(k), Fraction(r, 2**s))))
for a, b in PAIRS[::3]:
    if not (nan(a) or nan(b) or inf(a) or inf(b) or zero(b)):
        v, w = signed(a), signed(b)
        rest = abs(v) % abs(w)
        row("fmod", h(a), h(b), h(rnd(neg(a), rest)))
