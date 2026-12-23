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

#[test]
fn matches_exact_arithmetic() {
    let mut failures = Vec::new();
    let mut rows = 0;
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
        if got != f[f.len() - 1] {
            failures.push(format!("{line:?}: got {got}"));
        }
    }
    assert!(rows > 3000, "{rows}");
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
