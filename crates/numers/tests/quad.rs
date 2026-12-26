//! float128 against exact rational arithmetic: `data/quad.py` writes the expected answers.

use numers::f128;

fn q(hex: &str) -> f128 {
    f128::from_bits(u128::from_str_radix(hex, 16).unwrap())
}

fn show(x: f128) -> String {
    if x.is_nan() {
        "nan".to_string()
    } else {
        format!("{:032x}", x.to_bits())
    }
}

/// The rows whose answers are not exact: all others are correctly rounded.
const FUNCTIONS: [&str; 24] = [
    "exp",
    "expm1",
    "exp2",
    "log",
    "log2",
    "log10",
    "log1p",
    "sin",
    "cos",
    "tan",
    "arcsin",
    "arccos",
    "arctan",
    "arctan2",
    "sinh",
    "cosh",
    "tanh",
    "arcsinh",
    "arccosh",
    "arctanh",
    "cbrt",
    "hypot",
    "logaddexp",
    "power",
];

#[test]
fn matches_exact_arithmetic() {
    let mut failures = Vec::new();
    let (mut rows, mut ties) = (0, 0);
    for line in include_str!("data/quad.txt").lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let got = match f[0] {
            "add" => show(q(f[1]) + q(f[2])),
            "sub" => show(q(f[1]) - q(f[2])),
            "mul" => show(q(f[1]) * q(f[2])),
            "div" => show(q(f[1]) / q(f[2])),
            "sqrt" => show(q(f[1]).sqrt()),
            "trunc" => show(q(f[1]).trunc()),
            "floor" => show(q(f[1]).floor()),
            "ceil" => show(q(f[1]).ceil()),
            "rint" => show(q(f[1]).rint()),
            "exp" => show(q(f[1]).exp()),
            "expm1" => show(q(f[1]).exp_m1()),
            "sinh" => show(q(f[1]).sinh()),
            "cosh" => show(q(f[1]).cosh()),
            "tanh" => show(q(f[1]).tanh()),
            "exp2" => show(q(f[1]).exp2()),
            "arcsinh" => show(q(f[1]).asinh()),
            "arctan" => show(q(f[1]).atan()),
            "log" => show(q(f[1]).ln()),
            "log2" => show(q(f[1]).log2()),
            "log10" => show(q(f[1]).log10()),
            "sin" => show(q(f[1]).sin()),
            "cos" => show(q(f[1]).cos()),
            "tan" => show(q(f[1]).tan()),
            "arcsin" => show(q(f[1]).asin()),
            "arccos" => show(q(f[1]).acos()),
            "arctanh" => show(q(f[1]).atanh()),
            "log1p" => show(q(f[1]).ln_1p()),
            "arccosh" => show(q(f[1]).acosh()),
            "cbrt" => show(q(f[1]).cbrt()),
            "arctan2" => show(q(f[1]).atan2(q(f[2]))),
            "hypot" => show(q(f[1]).hypot(q(f[2]))),
            "logaddexp" => show(q(f[1]).logaddexp(q(f[2]))),
            "power" => show(q(f[1]).powf(q(f[2]))),
            "fmod" => show(q(f[1]).fmod(q(f[2]))),
            "toint" => q(f[1])
                .to_i128()
                .map_or("none".to_string(), |n| n.to_string()),
            "print" => format!("{:e}", q(f[1])),
            "parse" => show(f[1].parse::<f128>().unwrap()),
            "tof64" => {
                let x = q(f[1]).to_f64();
                if x.is_nan() {
                    "nan".to_string()
                } else {
                    format!("{:016x}", x.to_bits())
                }
            }
            other => panic!("unknown row {other}"),
        };
        rows += 1;
        // The functions round a value that is all but halfway between two float128s to either.
        let want = f[f.len() - 1];
        let steps = |s: &str| u128::from_str_radix(s, 16).unwrap_or(0);
        if FUNCTIONS.contains(&f[0]) && steps(&got).abs_diff(steps(want)) == 1 {
            ties += 1;
        } else if got != want {
            failures.push(format!("{line:?}: got {got}"));
        }
    }
    assert!(rows > 11_000 && ties < 5, "{rows} {ties}");
    assert!(
        failures.is_empty(),
        "{} of {rows} rows differ, the first:\n{}",
        failures.len(),
        failures[..failures.len().min(12)].join("\n")
    );
}

#[test]
fn text_round_trips_and_positional_display() {
    let third = f128::from(1u64) / f128::from(3u64);
    assert_eq!(third.to_string(), "0.3333333333333333333333333333333333");
    assert_eq!(f128::from(-1200i64).to_string(), "-1200");
    assert_eq!("2.5e-3".parse::<f128>().unwrap().to_string(), "0.0025");
    assert_eq!(f128::INFINITY.to_string(), "inf");
    for x in [third, f128::MAX, f128::from_bits(1), f128::from_f64(0.1)] {
        assert_eq!(format!("{x:e}").parse::<f128>().unwrap(), x);
        assert_eq!(x.to_string().parse::<f128>().unwrap(), x);
    }
}

#[test]
fn special_values() {
    let n = |s: &str| s.parse::<f128>().unwrap();
    let same = |a: f128, b: &str| assert_eq!(show(a), show(n(b)), "{a} {b}");
    for (base, y, want) in [
        ("0", "0", "1"),
        ("nan", "0", "1"),
        ("1", "nan", "1"),
        ("-0", "-3", "-inf"),
        ("-0", "3", "-0"),
        ("0", "-0.5", "inf"),
        ("-inf", "3", "-inf"),
        ("-inf", "2", "inf"),
        ("-1", "inf", "1"),
        ("0.5", "-inf", "inf"),
        ("-8", "0.5", "nan"),
        ("-2", "3", "-8"),
        ("10", "5000", "inf"),
        ("10", "-6000", "0"),
        (
            "2",
            "-16494",
            "6.475175119438025110924438958227646552e-4966",
        ),
    ] {
        same(n(base).powf(n(y)), want);
    }
    for (got, want) in [
        (n("-inf").exp(), "0"),
        (n("20000").exp(), "inf"),
        (n("0").ln(), "-inf"),
        (n("-1").ln(), "nan"),
        (n("-1").ln_1p(), "-inf"),
        (n("1000").log10(), "3"),
        (n("inf").sin(), "nan"),
        (n("-0").sin(), "-0"),
        (
            n("0").atan2(n("-0")),
            "3.141592653589793238462643383279502797",
        ),
        (n("1").atanh(), "inf"),
        (n("1").acos(), "0"),
        (
            n("180").to_radians(),
            "3.141592653589793238462643383279502797",
        ),
        (n("-27").cbrt(), "-3"),
        (n("3").ldexp(-2), "0.75"),
        (
            n("0").nextafter(n("-1")),
            "-6.475175119438025110924438958227646552e-4966",
        ),
        (n("-7").div_mod(n("2")).0, "-4"),
        (n("-7").div_mod(n("2")).1, "1"),
        (n("6").fmod(n("-3")), "0"),
    ] {
        same(got, want);
    }
    assert_eq!(n("12").frexp(), (n("0.75"), 4));
    assert_eq!(n("1").spacing(), n("2").powf(n("-112")));
}

#[test]
fn conversions_and_order() {
    // Every f64 is a float128, exactly.
    for x in [0.0, -0.0, 0.1, -1.5, 5e-324, f64::MAX, f64::INFINITY] {
        assert_eq!(f128::from_f64(x).to_f64().to_bits(), x.to_bits());
    }
    assert_eq!(f128::from(u64::MAX).to_string(), "18446744073709551615");
    assert_eq!(f128::from(i64::MIN).to_string(), "-9223372036854775808");
    let (one, two) = (f128::from(1u64), f128::from(2u64));
    assert!(one < two && -two < -one && -one < one);
    assert_eq!(f128::from_f64(0.0), f128::from_f64(-0.0));
    assert!(f128::NAN != f128::NAN && f128::NAN.partial_cmp(&one).is_none());
    assert_eq!((-two).abs(), two);
}

#[test]
fn bad_and_huge_text() {
    for s in [
        "", " ", "1 ", "e5", ".", "1e", "1e+", "0x1", "1.2.3", "--1", "infin",
    ] {
        assert!(s.parse::<f128>().is_err(), "{s:?}");
    }
    let long = format!("1.{}1", "0".repeat(100_000));
    assert_eq!(long.parse::<f128>().unwrap(), f128::from(1u64));
    let big = format!("1{}e-100000", "0".repeat(100_000));
    assert_eq!(big.parse::<f128>().unwrap(), f128::from(1u64));
}
