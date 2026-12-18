//! Track C polynomials against NumPy (`data/gen_track_c_cases.py`).

mod track_c_poly {
    use std::collections::HashMap;

    use numers::poly::{
        Basis, Cov, add, der, fit, poly, polydiv, polyfit, polyint, polyval, roots, val,
    };
    use numers::{Array, Complex, DType};

    fn golden() -> HashMap<String, Vec<f64>> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/track_c/poly.txt");
        std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|l| {
                let (k, v) = l.split_once('\t').unwrap();
                (
                    k.to_string(),
                    v.split(' ').map(|t| t.parse().unwrap()).collect(),
                )
            })
            .collect()
    }

    fn arr(v: &[f64]) -> Array {
        Array::from_vec(v.to_vec(), &[v.len()]).unwrap()
    }

    fn vals(a: &Array) -> Vec<f64> {
        a.astype(DType::F64).unwrap().to_vec::<f64>().unwrap()
    }

    #[track_caller]
    fn close(got: &[f64], want: &[f64], tol: f64) {
        assert_eq!(got.len(), want.len(), "got {got:?}, want {want:?}");
        for (g, w) in got.iter().zip(want) {
            assert!(
                (g - w).abs() <= tol * (1.0 + w.abs()),
                "got {got:?}, want {want:?}"
            );
        }
    }

    #[test]
    fn polyfit_matches_numpy() {
        let g = golden();
        let (x, y) = (arr(&g["x"]), arr(&g["y"]));
        let f = polyfit(&x, &y, 3, None, None, Cov::Scaled).unwrap();
        close(&vals(&f.coef), &g["fit_coef"], 1e-10);
        close(&vals(&f.residuals), &g["fit_res"], 1e-8);
        assert_eq!(f.rank as f64, g["fit_rank"][0]);
        close(&vals(&f.singular_values), &g["fit_sv"], 1e-12);
        close(&[f.rcond], &g["fit_rcond"], 1e-15);
        close(&vals(f.cov.as_ref().unwrap()), &g["fit_cov"], 1e-8);
        let u = polyfit(&x, &y, 3, None, None, Cov::Unscaled).unwrap();
        close(
            &vals(u.cov.as_ref().unwrap()),
            &g["fit_cov_unscaled"],
            1e-10,
        );
        let w = polyfit(&x, &y, 2, None, Some(&arr(&g["w"])), Cov::None).unwrap();
        close(&vals(&w.coef), &g["fit_w_coef"], 1e-10);

        let y2: Vec<f64> = g["y"]
            .iter()
            .zip(&g["y2b"])
            .flat_map(|(a, b)| [*a, *b])
            .collect();
        let y2 = Array::from_vec(y2, &[9, 2]).unwrap();
        let f2 = polyfit(&x, &y2, 2, None, None, Cov::Scaled).unwrap();
        assert_eq!(f2.coef.shape(), &[3, 2]);
        close(&vals(&f2.coef), &g["fit2_coef"], 1e-10);
        assert_eq!(f2.cov.as_ref().unwrap().shape(), &[3, 3, 2]);
        close(&vals(f2.cov.as_ref().unwrap()), &g["fit2_cov"], 1e-8);
    }

    #[test]
    fn legacy_functions_match_numpy() {
        let g = golden();
        let mut r = vals(&roots(&arr(&[1.0, -6.0, 11.0, -6.0])).unwrap());
        r.sort_by(f64::total_cmp);
        close(&r, &g["roots_real"], 1e-12);

        let rc = roots(&arr(&[1.0, 0.0, 4.0, 0.0, 0.0])).unwrap();
        assert_eq!(rc.dtype(), DType::C128);
        let mut rc = rc.to_vec::<Complex<f64>>().unwrap();
        rc.sort_by(|a, b| (a.re, a.im).partial_cmp(&(b.re, b.im)).unwrap());
        let flat: Vec<f64> = rc.iter().flat_map(|z| [z.re, z.im]).collect();
        close(&flat, &g["roots_complex"], 1e-12);

        close(
            &vals(&poly(&arr(&[1.0, 2.0, 3.0])).unwrap()),
            &g["poly"],
            1e-12,
        );
        let m = Array::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        close(&vals(&poly(&m).unwrap()), &g["poly_matrix"], 1e-12);
        let (q, r) = polydiv(&arr(&[1.0, 2.0, 3.0, 4.0]), &arr(&[2.0, 1.0])).unwrap();
        close(&vals(&q), &g["div_q"], 0.0);
        close(&vals(&r), &g["div_r"], 0.0);
        close(
            &vals(&polyint(&arr(&[3.0, 2.0, 1.0]), 2, &[1.0, 2.0]).unwrap()),
            &g["polyint"],
            1e-15,
        );
        close(
            &vals(&polyval(&arr(&[3.0, 0.0, -1.0]), &arr(&g["x"])).unwrap()),
            &g["polyval"],
            0.0,
        );
    }

    #[test]
    fn series_match_numpy() {
        let g = golden();
        let (x, y, c) = (arr(&g["x"]), arr(&g["y"]), arr(&g["c"]));
        let other = arr(&[1.0, 1.0, -2.0, -0.25, 0.75]);
        for (name, basis) in [
            ("power", Basis::Power),
            ("chebyshev", Basis::Chebyshev),
            ("legendre", Basis::Legendre),
            ("laguerre", Basis::Laguerre),
            ("hermite", Basis::Hermite),
            ("hermite_e", Basis::HermiteE),
        ] {
            close(
                &vals(&val(basis, &c, &x).unwrap()),
                &g[&format!("{name}_val")],
                1e-13,
            );
            close(
                &vals(&der(basis, &c, 2, 0.5).unwrap()),
                &g[&format!("{name}_der")],
                1e-14,
            );
            close(
                &vals(&fit(basis, &x, &y, 3, None, None).unwrap().coef),
                &g[&format!("{name}_fit")],
                1e-9,
            );
            close(
                &vals(&add(&c, &other).unwrap()),
                &g[&format!("{name}_add")],
                0.0,
            );
        }
    }
}
