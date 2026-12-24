"""Writes dtype_rules.txt, NumPy's answers that tests/dtype_rules.rs checks numers against.

Run with NumPy 2.x on a 64-bit little-endian Linux: python dtype_rules.py > dtype_rules.txt
Fields are separated by tabs.
"""

import itertools
import sys
import warnings

import numpy as np

warnings.simplefilter("error", DeprecationWarning)

TYPES = ["bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64",
         "float16", "float32", "float64", "complex64", "complex128"]
# The other dtypes, as `numpy.dtype` takes them.
UNITS = ["", "[Y]", "[M]", "[W]", "[D]", "[7D]", "[h]", "[s]", "[25s]", "[ms]", "[ns]", "[as]"]
OTHERS = (["U", "U3", "U30", "S", "S3", "S30", "V", "V3", "V8"] + ["M8" + u for u in UNITS] + ["m8" + u for u in UNITS]
          + ["i4,f8", "i8,f4", "f8,i4", "i4,f8,U3", "i4,(2,)f8", "i4,(3,)f8", "i4,S3", "i4,M8[s]", "i4,", "i4,V8"])
CASTINGS = ["no", "equiv", "safe", "same_kind", "unsafe"]
# Spellings that follow C's long, which is 32 bits on Windows.
C_LONG = {"l", "L", "long", "ulong"}
INTS = [0, 1, -1, 127, 128, 255, 256, -128, -129, 2**15, 2**16, -2**15 - 1, 2**31, 2**32,
        -2**31 - 1, 2**63 - 1, 2**63, 2**64 - 1, 2**64, -2**63, -2**63 - 1, 2**100, -2**100]
FLOATS = [0.0, 1.0, -2.5, 1e-10, 64999.0, 65000.0, 65001.0, 3.3e38, 3.4e38, 3.5e38, 1e300,
          float("inf"), float("-inf"), float("nan")]
SCALARS = [(f"i:{v}", v) for v in INTS] + [(f"f:{v!r}", v) for v in FLOATS] + [("c", 1j), ("true", True)]
FEW = [("i:-1", -1), ("i:300", 300), (f"i:{2**63}", 2**63), ("f:1.0", 1.0), ("c", 1j), ("true", True)]

out = sys.stdout


def name(d):
    """`d` as the Rust tests write it: its name if it is a plain number, else its `str()`."""
    if d.name in TYPES and d.isnative:
        return d.name
    if d.char in "gG":
        # numers has no extended precision
        d = np.dtype("f8" if d.char == "g" else "c16").newbyteorder("=" if d.isnative else "S")
        return d.name if d.isnative else d.str
    if d.kind in "OT" or d.subdtype or d.hasobject:
        return "error"
    return d.str if d.names is None else str(d)


def row(*fields):
    out.write("\t".join(map(str, fields)) + "\n")


# parse
spellings = {k for k in np.sctypeDict if isinstance(k, str)} | set(np.typecodes["All"])
for ch in set(np.typecodes["All"]) | set("biufcV"):
    for n in (1, 2, 3, 4, 8, 16):
        spellings.add(ch + str(n))
spellings |= {p + s for p in "<>=|" for s in list(spellings)}
# The size is read as C's strtol does: after spaces, with a sign.
spellings |= {"", " f8", "f8 ", "a", "Int64", "float 64", "<", "i8i8", "f08", "i+8", "<<f8", "i 8",
              "i+08", "b+1", "c016", "i 08 ", "i+ 8", "f-8", "i_8", "i-8", "?1", "B1", "<int8",
              "U5", "U 5", "U+5", "U-5", "U05", "U600000000", "S5", "S2147483648", "S2147483647", "V10", "V0", "str",
              "str_", "unicode", "bytes", "bytes_", "void", "string", "datetime64", "timedelta64", "datetime64[ns]",
              "timedelta64[ns]", "M8[25s]", "<M8[us]", ">M8[us]", "|M8[us]", "M8[s/10]", "M8[2s/10]", "M8[s/3]",
              "M8[D/7]", "M8[D/24]", "M8[Y/12]", "M8[W/7]", "M8[M/3]", "M8[generic]", "M8[2generic]", "M8[]", "M8[xx]",
              "M8[μs]", "M8[µs]", "M8[-3s]", "M8[+3s]", "M8[ 3s]", "M8[3 s]", "M8[99999999999s]",
              "M8[2147483647s]", "M8[2147483648s]", "m8[s", "m8s]", "M8 [s]", "M8[s] ", "M8[min]", "M8[m]", "M8[M]",
              "M8[s][s]", "i4,f8", "i4,", ",i4", "i4,,f8", "i4 , f8", " i4,f8", "i4,f8 ", "i4,(2,3)f8,S3", "i4,3i4",
              "i4,1i4", "i4,(1,)i4", "i4,()i4", "i4,(3)i4", "i4,0i4", "(2,)i4,", "3i4", "(3,)i4", "i4,M8[s]",
              "i4,M8[s],m8[25us]", "i4,U,S", "i4,xx", "i4,>f8", "i4,<f8", "<i4,>S3", "(2,3)i4,f8", "(2, 3)i4,f8",
              "( 2,3 )i4,f8", "i4,(2,3) f8", "i4,-3f8", "bool,?", "i4;f8", "i4 f8", "int64,float64", "i4,f8,",
              "2(3,)i4,f8", "i4,(2,(3,))f8"}
for s in sorted(spellings):
    try:
        d = np.dtype(s)
        ours = name(d)
    except (TypeError, ValueError, SyntaxError, DeprecationWarning):
        ours = "error"
    body = s.lstrip("<>=|")
    if body == "c32":
        ours = "error"  # sizes say what the bytes of data are, which are not those of two doubles
    elif body == "f16" or s == "float128":
        # numers' float128 is IEEE binary128, where NumPy's is the long double of the machine.
        ours = ">f16" if s.startswith(">") else "float128"
    row("parse", s, ours, "clong" if body in C_LONG else "")

# promote_types
for a, b in itertools.product(TYPES, TYPES):
    row("promote", a, b, np.promote_types(a, b).name)
ALL = TYPES + OTHERS
MIXED = [(a, b) for a, b in itertools.product(ALL, ALL) if a in OTHERS or b in OTHERS]
for a, b in MIXED:
    try:
        ours = name(np.promote_types(a, b))
    except (TypeError, OverflowError):
        ours = "error"
    row("promote", a, b, ours)

# can_cast
for a, b, c in itertools.product(TYPES, TYPES, CASTINGS):
    row("cast", a, b, c, str(np.can_cast(a, b, c)).lower())
for a, b in MIXED:
    row("casts", a, b, *(str(np.can_cast(a, b, c)).lower() for c in CASTINGS))


# result_type: numpy's type, or "error" where numpy gives object or converting a Python int to the
# result raises OverflowError, as the operation then does.
def result(args):
    values = [v for _, v in args]
    d = np.result_type(*values)
    if d.kind not in "biufc":
        return name(d)
    for v in values:
        if type(v) is int:
            try:
                np.asarray(v, dtype=d)
            except OverflowError:
                return "error"
    return d.name


def check_op(t, v, expect):
    # The operation must agree with the "error" above.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            np.add(np.ones(1, t), v)
        assert expect != "error", (t, v)
    except OverflowError:
        assert expect == "error", (t, v)


def arg_of(t):
    return (t, np.ones(1, t))


combos = [[s] for s in SCALARS]
combos += [list(p) for p in itertools.product(SCALARS, SCALARS)]
combos += [[arg_of(t), s] for t in TYPES for s in SCALARS]
combos += [[s, arg_of(t)] for t in TYPES for s in FEW]
combos += [[arg_of(t), arg_of(u), s] for t in TYPES for u in TYPES for s in FEW]
combos += [[arg_of(t), s, r] for t in TYPES for s in FEW for r in FEW]
for args in combos:
    expect = result(args)
    if len(args) == 2 and args[0][0] in TYPES and args[1][0] not in TYPES:
        check_op(args[0][0], args[1][1], expect)
    row("result", *[n for n, _ in args], expect)
for t, s in itertools.product(OTHERS, FEW):
    try:
        d = np.result_type(np.dtype(t), s[1])
        ours = name(d)
        if type(s[1]) is int:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)  # a timedelta without a unit
                np.asarray(s[1], d)  # OverflowError, as the operation then raises
    except (TypeError, ValueError, OverflowError):
        ours = "error"
    row("result", t, s[0], ours)

# min_scalar_type: "none" for float16 and object, which numers does not have.
for n, v in SCALARS:
    if n == "c":
        continue
    d = np.min_scalar_type(v)
    row("min", n, d.name if d.name in TYPES else "none")

# common_type: "error" for TypeError (bool); float16 with no arguments.
for args in [[]] + [[t] for t in TYPES] + [list(p) for p in itertools.product(TYPES, TYPES)]:
    try:
        d = np.dtype(np.common_type(*[np.ones(1, t) for t in args]))
        ours = d.name if d.name in TYPES else "error"
    except TypeError:
        ours = "error"
    row("common", *args, ours)
