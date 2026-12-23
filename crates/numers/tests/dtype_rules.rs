//! numers' dtype names and promotion rules against NumPy's, from `data/dtype_rules.txt`, which
//! `data/dtype_rules.py` writes.

use std::ffi::c_long;
use std::mem::size_of;

use numers::structured::parenthesized_count;
use numers::{
    Casting, DType, Operand, can_cast, common_type, min_scalar_type, promote_types, result_type,
};

const TYPES: [DType; 14] = [
    DType::Bool,
    DType::I8,
    DType::U8,
    DType::I16,
    DType::U16,
    DType::I32,
    DType::U32,
    DType::I64,
    DType::U64,
    DType::F16,
    DType::F32,
    DType::F64,
    DType::C64,
    DType::C128,
];

fn dtype(name: &str) -> DType {
    match TYPES.iter().find(|d| d.name() == name) {
        Some(d) => *d,
        None => DType::parse(name).unwrap_or_else(|e| panic!("{name}: {e}")),
    }
}

/// A dtype as the data writes it: numbers by name, others as NumPy's `str`.
fn text(d: DType) -> String {
    match d {
        DType::Struct(_) => d.to_string(),
        d if d.is_numeric() || d == DType::F128 => d.name().into(),
        d => d.typestr(),
    }
}

/// [`text`], or "error" for no type; "none" in the data is the same.
fn got(d: Option<DType>) -> String {
    d.map_or("error".into(), text)
}

fn expected(name: &str) -> String {
    name.replace("none", "error")
}

fn operand(s: &str) -> Operand {
    match s {
        "c" => Operand::Complex,
        "true" => Operand::Bool,
        _ => match s.split_once(':') {
            Some(("i", v)) => Operand::Int(v.parse().unwrap()),
            Some(("f", v)) => Operand::Float(v.parse().unwrap()),
            _ => Operand::Array(dtype(s)),
        },
    }
}

fn casting(s: &str) -> Casting {
    match s {
        "no" => Casting::No,
        "equiv" => Casting::Equiv,
        "safe" => Casting::Safe,
        "same_kind" => Casting::SameKind,
        _ => Casting::Unsafe,
    }
}

#[test]
fn matches_numpy() {
    let data = include_str!("data/dtype_rules.txt");
    let mut failures = Vec::new();
    let mut counts = [0; 7];
    for line in data.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let (got, want) = match f[0] {
            "parse" => {
                counts[0] += 1;
                let mut want = expected(f[2]);
                // Generated where C's long has 64 bits.
                if f[3] == "clong" && size_of::<c_long>() == 4 {
                    // By name (`int64`), or by size with a byte order (`>i8`).
                    want = want
                        .replace("64", "32")
                        .replace("i8", "i4")
                        .replace("u8", "u4");
                }
                // numers-py warns where NumPy deprecates a spelling; the data holds NumPy's answer
                // with warnings as errors.
                let parsed = DType::parse(f[1]).ok();
                (got(parsed.filter(|_| !parenthesized_count(f[1]))), want)
            }
            "promote" => {
                counts[1] += 1;
                (
                    got(promote_types(dtype(f[1]), dtype(f[2])).ok()),
                    expected(f[3]),
                )
            }
            "cast" => {
                counts[2] += 1;
                let got = can_cast(dtype(f[1]), dtype(f[2]), casting(f[3]));
                (got.to_string(), f[4].to_string())
            }
            "casts" => {
                counts[6] += 1;
                let rules = ["no", "equiv", "safe", "same_kind", "unsafe"];
                let allowed = rules.map(|c| can_cast(dtype(f[1]), dtype(f[2]), casting(c)));
                (allowed.map(|b| b.to_string()).join(" "), f[3..].join(" "))
            }
            "result" => {
                counts[3] += 1;
                let (want, args) = f[1..].split_last().unwrap();
                let args: Vec<Operand> = args.iter().map(|s| operand(s)).collect();
                (got(result_type(&args).ok()), expected(want))
            }
            "min" => {
                counts[4] += 1;
                (got(min_scalar_type(operand(f[1]))), expected(f[2]))
            }
            "common" => {
                counts[5] += 1;
                let (want, args) = f[1..].split_last().unwrap();
                let args: Vec<DType> = args.iter().map(|s| dtype(s)).collect();
                (got(common_type(&args).ok()), expected(want))
            }
            other => panic!("unknown row {other}"),
        };
        if got != want {
            failures.push(format!("{line:?}: got {got}, numpy {want}"));
        }
    }
    assert!(counts.iter().all(|&n| n > 0), "{counts:?}");
    assert!(
        failures.is_empty(),
        "{} of {} rows differ:\n{}",
        failures.len(),
        data.lines().count(),
        failures[..failures.len().min(40)].join("\n")
    );
}

#[test]
fn opaque() {
    let v8 = DType::opaque(8, 8).unwrap();
    assert_eq!(promote_types(v8, v8), Ok(v8));
    assert!(promote_types(v8, DType::F64).is_err());
    assert!(can_cast(v8, v8, Casting::No));
    assert!(!can_cast(v8, DType::F64, Casting::SameKind));
    assert!(result_type(&[Operand::Array(v8), Operand::Int(1)]).is_err());
    assert!(result_type(&[]).is_err());
}
