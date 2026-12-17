//! Track C formatting helpers against NumPy (`data/gen_track_c_cases.py`).

mod track_c_misc {
    use numers::Scalar;
    use numers::misc::{
        FloatPos, FloatSci, Trim, base_repr, binary_repr, format_float_positional,
        format_float_scientific,
    };

    fn positional(case: usize) -> FloatPos {
        let d = FloatPos::default();
        match case {
            0 => d,
            1 => FloatPos {
                precision: Some(3),
                ..d
            },
            2 => FloatPos {
                precision: Some(3),
                unique: false,
                ..d
            },
            3 => FloatPos {
                trim: Trim::Dot,
                ..d
            },
            4 => FloatPos {
                trim: Trim::Zero,
                ..d
            },
            5 => FloatPos {
                trim: Trim::Minus,
                ..d
            },
            6 => FloatPos { sign: true, ..d },
            7 => FloatPos {
                pad_left: Some(5),
                pad_right: Some(4),
                ..d
            },
            8 => FloatPos {
                precision: Some(4),
                fractional: false,
                ..d
            },
            9 => FloatPos {
                min_digits: Some(5),
                ..d
            },
            10 => FloatPos {
                precision: Some(2),
                unique: false,
                trim: Trim::Minus,
                ..d
            },
            _ => unreachable!(),
        }
    }

    fn scientific(case: usize) -> FloatSci {
        let d = FloatSci::default();
        match case {
            0 => d,
            1 => FloatSci {
                precision: Some(3),
                ..d
            },
            2 => FloatSci {
                precision: Some(3),
                unique: false,
                ..d
            },
            3 => FloatSci {
                trim: Trim::Minus,
                ..d
            },
            4 => FloatSci {
                exp_digits: Some(3),
                ..d
            },
            5 => FloatSci {
                sign: true,
                pad_left: Some(4),
                ..d
            },
            6 => FloatSci {
                min_digits: Some(4),
                ..d
            },
            _ => unreachable!(),
        }
    }

    #[test]
    fn formats_match_numpy() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/track_c/formats.txt"
        );
        let mut failures = Vec::new();
        for line in std::fs::read_to_string(path).unwrap().lines() {
            let f: Vec<&str> = line.split('\t').collect();
            let want = f[4];
            let got = match f[0] {
                "pos" | "sci" => {
                    let v: f64 = f[3].parse().unwrap();
                    let x = if f[2] == "f32" {
                        Scalar::F32(v as f32)
                    } else {
                        Scalar::F64(v)
                    };
                    let case = f[1].parse().unwrap();
                    if f[0] == "pos" {
                        format_float_positional(x, &positional(case))
                    } else {
                        format_float_scientific(x, &scientific(case))
                    }
                    .unwrap()
                }
                "base" => base_repr(
                    f[1].parse().unwrap(),
                    f[2].parse().unwrap(),
                    f[3].parse().unwrap(),
                )
                .unwrap(),
                "bin" => {
                    let width = f[2].parse().ok();
                    binary_repr(f[1].parse().unwrap(), width).unwrap_or_else(|_| "ERR".into())
                }
                other => panic!("unknown case {other}"),
            };
            if got != want {
                failures.push(format!("{line}\n  got: {got:?}"));
            }
        }
        assert!(
            failures.is_empty(),
            "{} failures:\n{}",
            failures.len(),
            failures.join("\n")
        );
    }
}
