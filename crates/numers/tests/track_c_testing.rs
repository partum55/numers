//! Track C assertion messages against NumPy's (`data/gen_track_c_cases.py`).

mod track_c_testing {
    use numers::Array;
    use numers::testing::{
        assert_allclose, assert_almost_equal, assert_approx_equal, assert_array_equal,
        assert_array_less, assert_array_max_ulp,
    };

    fn f(v: &[f64]) -> Array {
        Array::from_vec(v.to_vec(), &[v.len()]).unwrap()
    }

    fn i(v: &[i64]) -> Array {
        Array::from_vec(v.to_vec(), &[v.len()]).unwrap()
    }

    fn b(v: &[bool]) -> Array {
        Array::from_vec(
            v.iter().map(|&x| numers::RawBool::from(x)).collect(),
            &[v.len()],
        )
        .unwrap()
    }

    #[test]
    fn messages_match_numpy() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/track_c/messages.txt"
        );
        let golden = std::fs::read_to_string(path).unwrap();
        let (nan, inf) = (f64::NAN, f64::INFINITY);
        let m22 = Array::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let s2 = Array::from_vec(vec![2i64], &[]).unwrap();
        let mut failures = Vec::new();
        for line in golden.lines() {
            let (name, want) = line.split_once('\t').unwrap();
            let want = want.replace("\\n", "\n");
            let got = match name {
                "allclose" => assert_allclose(
                    &f(&[1.0, 2.0, 3.1]),
                    &f(&[1.0, 2.0, 3.0]),
                    1e-7,
                    0.0,
                    true,
                    false,
                ),
                "allclose_nan" => assert_allclose(
                    &f(&[1.0, nan, 3.0]),
                    &f(&[1.0, 2.0, 3.0]),
                    1e-3,
                    0.0,
                    true,
                    false,
                ),
                "allclose_shapes" => assert_allclose(&m22, &f(&[1.0, 2.5]), 1e-7, 0.1, true, false),
                "allclose_inf" => {
                    assert_allclose(&f(&[1.0, inf]), &f(&[1.0, -inf]), 1e-7, 0.0, true, false)
                }
                "equal_int" => assert_array_equal(&i(&[1, 2, 3]), &i(&[1, 2, 4]), false),
                "equal_shapes" => assert_array_equal(&i(&[1, 2, 3]), &i(&[1, 2]), false),
                "equal_nan" => assert_array_equal(&f(&[1.0, nan]), &f(&[1.0, 1.0]), false),
                "equal_strict" => assert_array_equal(&i(&[1, 2]), &f(&[1.0, 2.0]), true),
                "equal_scalar" => assert_array_equal(&i(&[1, 2, 3]), &s2, false),
                "equal_bool" => assert_array_equal(&b(&[true, false]), &b(&[true, true]), false),
                "less" => assert_array_less(&f(&[1.0, 5.0]), &f(&[2.0, 3.0]), false),
                "almost" => assert_almost_equal(&f(&[1.0, 2.0]), &f(&[1.0, 2.001]), 4),
                "approx" => assert_approx_equal(1.234, 1.235, 4),
                "ulp" => assert_array_max_ulp(&f(&[1.0]), &f(&[1.0 + 4e-16]), 1.0, None),
                other => panic!("unknown case {other}"),
            };
            let got = got.map_or_else(|d| d.to_string(), |()| "PASS".into());
            if got != want {
                failures.push(format!("{name}:\n got: {got:?}\nwant: {want:?}"));
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
