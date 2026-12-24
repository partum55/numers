//! faer's parallelism is one setting for the whole process, which belongs to the program: numers
//! neither reads nor changes it. Alone in its binary, since these tests change it.

use numers::{Array, linalg, random};

/// Every routine that uses faer, on matrices that take one thread and that take numers' pool.
fn every_routine() {
    for n in [4, 820] {
        let a = Array::from_vec(
            (0..n * n)
                .map(|i| if i % (n + 1) == 0 { n as f64 } else { 1.0 })
                .collect(),
            &[n, n],
        )
        .unwrap();
        let b = Array::from_vec(vec![1.0_f64; n], &[n]).unwrap();
        linalg::matmul(&a, &a).unwrap();
        linalg::solve(&a, &b).unwrap();
        linalg::inv(&a).unwrap();
        linalg::det(&a).unwrap();
        linalg::cholesky(&a, false).unwrap();
        linalg::qr(&a, false).unwrap();
        linalg::svdvals(&a).unwrap();
        linalg::eigvalsh(&a, false).unwrap();
        // The rest are slow without optimizations at the larger size.
        if n > 4 {
            continue;
        }
        linalg::svd(&a, true).unwrap();
        linalg::eigh(&a, true).unwrap();
        linalg::eig(&a).unwrap();
        linalg::eigvals(&a).unwrap();
        linalg::lstsq(&a, &b, None).unwrap();
        for hermitian in [false, true] {
            linalg::pinv(&a, None, hermitian).unwrap();
        }
        let mean = Array::from_vec(vec![0.0_f64; n], &[n]).unwrap();
        let mut rng = random::Generator::from_u64(1);
        for method in [random::MvNormMethod::Eigh, random::MvNormMethod::Svd] {
            rng.multivariate_normal(&mean, &a, Some(&[2]), 1e-8, method, true)
                .unwrap();
        }
    }
}

#[test]
fn the_global_parallelism_is_left_alone() {
    // Any read of the setting panics now.
    faer::disable_global_parallelism();
    every_routine();
    // And a value of the program's is still there afterwards.
    faer::set_global_parallelism(faer::Par::rayon(3));
    every_routine();
    assert_eq!(faer::get_global_parallelism().degree(), 3);
}
