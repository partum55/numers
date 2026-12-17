//! Public-surface tests for `numers::random`: bit-exact streams against NumPy 2.3
//! (`np.random.default_rng(seed)`), parameter broadcasting, 0-d / empty / 10-D sizes,
//! negative-stride views, and error variants.

use numers::random::{IntParam, Param};
use numers::{Array, DType, Error, Generator, Pcg64};

fn rng() -> Generator {
    Generator::from_u64(42)
}

fn close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= 1e-12 * w.abs().max(1.0),
            "{got:?} vs {want:?}"
        );
    }
}

fn f64s(a: &Array) -> Vec<f64> {
    a.to_vec::<f64>().expect("f64 array")
}

#[test]
fn float_streams_match_numpy() {
    let a = rng().random(&[3], DType::F64).unwrap();
    assert_eq!(a.dtype(), DType::F64);
    close(
        &f64s(&a),
        &[0.7739560485559633, 0.4388784397520523, 0.8585979199113825],
    );

    let a = rng().random(&[3], DType::F32).unwrap();
    assert_eq!(a.dtype(), DType::F32);
    assert_eq!(
        a.to_vec::<f32>().unwrap(),
        [0.08925092_f32, 0.773956, 0.6545715]
    );

    let a = rng().standard_normal(&[4], DType::F64).unwrap();
    close(
        &f64s(&a),
        &[
            0.30471707975443135,
            -1.0399841062404955,
            0.7504511958064572,
            0.9405647163912139,
        ],
    );
    let a = rng().standard_normal(&[3], DType::F32).unwrap();
    assert_eq!(
        a.to_vec::<f32>().unwrap(),
        [0.14190717_f32, -1.6685079, -1.332108]
    );

    let a = rng().standard_exponential(&[3], DType::F64).unwrap();
    close(
        &f64s(&a),
        &[2.4042086039659947, 2.3361896558244535, 2.384760999874255],
    );
}

#[test]
fn integers_small_dtypes_match_numpy() {
    let a = rng()
        .integers(
            IntParam::from(-5_i64),
            Some(5_i64.into()),
            Some(&[6]),
            DType::I8,
            false,
        )
        .unwrap();
    assert_eq!(a.dtype(), DType::I8);
    assert_eq!(a.to_vec::<i8>().unwrap(), [0, -4, 3, -5, 4, -4]);

    let a = rng()
        .integers(
            0_i64.into(),
            Some(1000_i64.into()),
            Some(&[5]),
            DType::U16,
            false,
        )
        .unwrap();
    assert_eq!(a.to_vec::<u16>().unwrap(), [150, 89, 983, 773, 999]);

    let a = rng()
        .integers(
            0_i64.into(),
            Some(2_i64.into()),
            Some(&[6]),
            DType::Bool,
            false,
        )
        .unwrap();
    assert_eq!(a.dtype(), DType::Bool);
    let got: Vec<bool> = (0..6)
        .map(|i| a.get_scalar(&[i]).unwrap() == numers::Scalar::Bool(true))
        .collect();
    assert_eq!(got, [false, false, false, true, false, false]);
}

#[test]
fn integers_broadcast_array_bounds() {
    let low = Array::from_vec(vec![0_i64, 100], &[2, 1]).unwrap();
    let high = Array::from_vec(vec![110_i64, 200, 300], &[3]).unwrap();
    let a = rng()
        .integers((&low).into(), Some((&high).into()), None, DType::I64, false)
        .unwrap();
    assert_eq!(a.shape(), [2, 3]);
    assert_eq!(a.to_vec::<i64>().unwrap(), [9, 154, 196, 104, 143, 271]);
}

#[test]
fn normal_and_uniform_broadcast_params() {
    let loc = Array::from_vec(vec![0.0_f64, 10.0, 100.0], &[3]).unwrap();
    let scale = Array::from_vec(vec![1.0_f64, 2.0], &[2, 1]).unwrap();
    let a = rng()
        .normal(Param::from(&loc), Param::from(&scale), None)
        .unwrap();
    assert_eq!(a.shape(), [2, 3]);
    close(
        &f64s(&a),
        &[
            0.30471707975443135,
            8.960015893759504,
            100.75045119580646,
            1.8811294327824277,
            6.097929622692327,
            97.39564098627537,
        ],
    );

    let low = Array::from_vec(vec![0.0_f64, 1.0], &[2]).unwrap();
    let a = rng()
        .uniform((&low).into(), 3.0.into(), Some(&[2, 2]))
        .unwrap();
    close(
        &f64s(&a),
        &[
            2.32186814566789,
            1.8777568795041046,
            2.5757937597341476,
            2.3947360581187276,
        ],
    );

    let s = Array::from_vec(vec![1.0_f64, 2.0, 3.0], &[3]).unwrap();
    let a = rng().exponential((&s).into(), None).unwrap();
    close(
        &f64s(&a),
        &[2.4042086039659947, 4.672379311648907, 7.154282999622765],
    );
}

#[test]
fn discrete_distributions_match_numpy() {
    let lam = Array::from_vec(vec![1.0_f64, 5.0, 50.0], &[3]).unwrap();
    let a = rng().poisson((&lam).into(), None).unwrap();
    assert_eq!(a.to_vec::<i64>().unwrap(), [1, 6, 49]);

    let a = rng()
        .binomial(10_i64.into(), 0.3.into(), Some(&[3]))
        .unwrap();
    assert_eq!(a.to_vec::<i64>().unwrap(), [4, 3, 5]);

    let a = rng().gamma(2.0.into(), 1.5.into(), Some(&[3])).unwrap();
    close(
        &f64s(&a),
        &[3.137725905749924, 4.253018384678798, 2.7558233704607065],
    );
}

#[test]
fn binomial_btpe_matches_numpy() {
    let a = rng()
        .binomial(100_i64.into(), 0.3.into(), Some(&[3]))
        .unwrap();
    assert_eq!(a.to_vec::<i64>().unwrap(), [33, 29, 35]);
    let n = Array::from_vec(vec![10_i64, 100], &[2]).unwrap();
    let a = rng().binomial((&n).into(), 0.3.into(), None).unwrap();
    assert_eq!(a.to_vec::<i64>().unwrap(), [4, 29]);
    // p > 0.5 flip and a p near 0.5
    let a = rng()
        .binomial(1000_i64.into(), 0.7.into(), Some(&[8]))
        .unwrap();
    assert_eq!(
        a.to_vec::<i64>().unwrap(),
        [705, 724, 707, 711, 696, 688, 678, 694]
    );
    let a = rng()
        .binomial(500_i64.into(), 0.45.into(), Some(&[8]))
        .unwrap();
    assert_eq!(
        a.to_vec::<i64>().unwrap(),
        [207, 220, 217, 235, 242, 221, 247, 240]
    );
}

#[test]
fn choice_without_replacement_matches_numpy() {
    let c = rng().choice_range(10, &[4], false, None, true).unwrap();
    assert_eq!(c.to_vec::<i64>().unwrap(), [4, 0, 5, 6]);
    let c = rng().choice_range(10, &[4], false, None, false).unwrap();
    assert_eq!(c.to_vec::<i64>().unwrap(), [0, 6, 5, 4]);
    let c = rng().choice_range(1000, &[4], false, None, true).unwrap();
    assert_eq!(c.to_vec::<i64>().unwrap(), [438, 88, 653, 772]);
    // pop_size > 10000: Floyd below the cutoff, tail shuffle above it
    let head = |n: usize, k: usize, shuffle: bool| {
        let c = rng().choice_range(n, &[k], false, None, shuffle).unwrap();
        c.to_vec::<i64>().unwrap()[..5].to_vec()
    };
    assert_eq!(head(20000, 500, true), [8305, 18068, 7297, 2318, 8047]);
    assert_eq!(head(20000, 1500, false), [19404, 8644, 14443, 10198, 7981]);
    assert_eq!(head(20000, 20000, true), [12883, 15339, 496, 9351, 2525]);
}

#[test]
fn zero_d_empty_and_10d_sizes() {
    let a = rng().normal(5.0.into(), 2.0.into(), Some(&[])).unwrap();
    assert_eq!(a.ndim(), 0);
    close(&f64s(&a), &[5.609434159508862]);

    let a = rng().normal(0.0.into(), 1.0.into(), Some(&[0, 3])).unwrap();
    assert_eq!(a.shape(), [0, 3]);
    assert!(a.is_empty());

    let shape = [1, 1, 1, 1, 1, 1, 1, 1, 1, 2];
    let a = rng().random(&shape, DType::F64).unwrap();
    assert_eq!(a.shape(), shape);
    close(&f64s(&a), &[0.7739560485559633, 0.4388784397520523]);

    let shape = [1, 1, 1, 1, 1, 1, 1, 1, 1, 3];
    let a = Generator::from_u64(7)
        .integers(
            0_i64.into(),
            Some(10_i64.into()),
            Some(&shape),
            DType::I64,
            false,
        )
        .unwrap();
    assert_eq!(a.shape(), shape);
    assert_eq!(a.to_vec::<i64>().unwrap(), [9, 6, 6]);
}

#[test]
fn permutation_choice_shuffle_match_numpy() {
    let p = rng().permutation_range(10).unwrap();
    assert_eq!(p.to_vec::<i64>().unwrap(), [5, 6, 0, 7, 3, 2, 4, 9, 1, 8]);

    let src = Array::from_vec(vec![1_i64, 2, 3, 4, 5, 6], &[3, 2]).unwrap();
    let c = rng().choice(&src, &[2], true, None, 0, true).unwrap();
    assert_eq!(c.shape(), [2, 2]);
    assert_eq!(c.to_vec::<i64>().unwrap(), [1, 2, 5, 6]);

    let a = Array::from_vec((0..6).map(f64::from).collect::<Vec<_>>(), &[6]).unwrap();
    rng().shuffle(&a, 0).unwrap();
    assert_eq!(f64s(&a), [3.0, 2.0, 5.0, 4.0, 1.0, 0.0]);

    let m = Array::from_vec((0..6).map(f64::from).collect::<Vec<_>>(), &[2, 3]).unwrap();
    let p = rng().permutation(&m, 1).unwrap();
    assert_eq!(f64s(&p), [2.0, 1.0, 0.0, 5.0, 4.0, 3.0]);
}

#[test]
fn shuffle_negative_stride_view_writes_through() {
    let base = Array::from_vec((0..6).map(f64::from).collect::<Vec<_>>(), &[6]).unwrap();
    let rev = base.slice(0, 5, -1, 6).unwrap();
    rng().shuffle(&rev, 0).unwrap();
    assert_eq!(f64s(&base), [5.0, 4.0, 1.0, 0.0, 3.0, 2.0]);
}

#[test]
fn bad_parameters_are_errors() {
    assert!(rng().normal(0.0.into(), (-1.0).into(), None).is_err());
    assert!(
        rng()
            .uniform(0.0.into(), f64::INFINITY.into(), None)
            .is_err()
    );
    assert!(rng().poisson((-1.0).into(), None).is_err());
    assert!(rng().binomial((-1_i64).into(), 0.5.into(), None).is_err());
    assert!(
        rng()
            .integers(5_i64.into(), Some(5_i64.into()), None, DType::I64, false)
            .is_err()
    );
    assert!(
        rng()
            .integers(0_i64.into(), Some(300_i64.into()), None, DType::U8, false)
            .is_err()
    );
    let low = Array::from_vec(vec![0_i64, 100], &[2, 1]).unwrap();
    let high = Array::from_vec(vec![10_i64, 200, 300], &[3]).unwrap();
    assert!(
        rng()
            .integers((&low).into(), Some((&high).into()), None, DType::I64, false)
            .is_err()
    );
    assert!(matches!(
        rng().random(&[3], DType::I32),
        Err(Error::IncompatibleDType { .. } | Error::InvalidValue | Error::NotImplemented(_))
    ));
    let z = Array::from_vec(vec![0.0_f64; 3], &[3]).unwrap();
    let o = Array::from_vec(vec![1.0_f64; 2], &[2]).unwrap();
    assert_eq!(
        rng().normal((&z).into(), (&o).into(), None).unwrap_err(),
        Error::ShapeMismatch
    );
    let mut ro = Array::from_vec(vec![0.0_f64; 3], &[3]).unwrap();
    ro.set_read_only();
    assert_eq!(rng().shuffle(&ro, 0).unwrap_err(), Error::ReadOnly);
}

#[test]
fn pcg64_jumped_and_random_raw_match_numpy() {
    let a = Pcg64::from_u64(1);
    assert_eq!(a.jumped(1).state, 271889992655881058428515020946639284357);
    assert_eq!(a.jumped(3).state, 319947800123466975494046211429467919431);
    let raw = Pcg64::from_u64(42).random_raw(&[3]).unwrap();
    assert_eq!(raw.dtype(), DType::U64);
    assert_eq!(
        raw.to_vec::<u64>().unwrap(),
        [
            14276969152011380360,
            8095878257575067585,
            15838336090824644132
        ]
    );
}
