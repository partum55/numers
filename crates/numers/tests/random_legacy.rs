//! `numers::random::RandomState` and `Mt19937` against NumPy 2.5 (`np.random.RandomState(seed)`).

use numers::random::{BitGenerator, Mt19937, RandomState};
use numers::{Array, DType, Error, Generator, Result};

type Draw = fn(&mut RandomState, Option<&[usize]>) -> Result<Array>;

fn f64s(a: &Array) -> Vec<f64> {
    a.to_vec().expect("a float64 array")
}

fn i64s(a: &Array) -> Vec<i64> {
    a.to_vec().expect("an int64 array")
}

/// Equal but for the last digits, which depend on the platform's libm.
fn close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= 1e-12 * w.abs(), "{got:?} vs {want:?}");
    }
}

#[test]
fn float_distributions_match_numpy() {
    // The seed is 1234; the last digit may depend on the platform's libm.
    let cases: &[(&str, Draw, [f64; 3])] = &[
        (
            "random_sample",
            |r, s| r.random_sample(s),
            [0.1915194503788923, 0.6221087710398319, 0.4377277390071145],
        ),
        (
            "standard_normal",
            |r, s| r.standard_normal(s),
            [0.47143516373249306, -1.1909756947064645, 1.4327069684260973],
        ),
        (
            "standard_exponential",
            |r, s| r.standard_exponential(s),
            [0.2125986576184801, 0.9731488788453261, 0.5757690962312655],
        ),
        (
            "standard_cauchy",
            |r, s| r.standard_cauchy(s),
            [-0.3958394498123541, -4.582434926304842, -0.8122394439910375],
        ),
        (
            "uniform",
            |r, s| r.uniform((-1.0).into(), 3.5.into(), s),
            [-0.13816247329498466, 1.7994894696792434, 0.9697748255320151],
        ),
        (
            "normal",
            |r, s| r.normal(1.0.into(), 2.0.into(), s),
            [1.9428703274649861, -1.381951389412929, 3.8654139368521947],
        ),
        (
            "lognormal",
            |r, s| r.lognormal(0.5.into(), 0.25.into(), s),
            [1.8549519466131767, 1.224161446740049, 2.358855967822673],
        ),
        (
            "exponential",
            |r, s| r.exponential(2.0.into(), s),
            [0.4251973152369602, 1.9462977576906522, 1.151538192462531],
        ),
        (
            "standard_gamma",
            |r, s| r.standard_gamma(0.3.into(), s),
            [
                0.0040492658339258214,
                0.06368154084413746,
                0.46160296152558333,
            ],
        ),
        (
            "standard_gamma",
            |r, s| r.standard_gamma(1.0.into(), s),
            [0.2125986576184801, 0.9731488788453261, 0.5757690962312655],
        ),
        (
            "gamma",
            |r, s| r.gamma(3.0.into(), 2.0.into(), s),
            [7.025954320458064, 2.312609864381728, 3.3090933607984283],
        ),
        (
            "beta",
            |r, s| r.beta(0.5.into(), 0.7.into(), s),
            [0.06739102231850441, 0.212963770389033, 0.7957335905174617],
        ),
        (
            "beta",
            |r, s| r.beta(2.0.into(), 3.0.into(), s),
            [0.6704445919560567, 0.16981928339503802, 0.7987362489511237],
        ),
        (
            "chisquare",
            |r, s| r.chisquare(3.0.into(), s),
            [3.5071026223012223, 0.5902957194791801, 1.0971892548667248],
        ),
        (
            "noncentral_chisquare",
            |r, s| r.noncentral_chisquare(3.0.into(), 2.0.into(), s),
            [0.5700401761348988, 14.918371496808135, 3.25263125846528],
        ),
        (
            "noncentral_chisquare",
            |r, s| r.noncentral_chisquare(0.5.into(), 2.0.into(), s),
            [0.29956791275801703, 6.740003929261974, 0.8646389321677909],
        ),
        (
            "f",
            |r, s| r.f(3.0.into(), 5.0.into(), s),
            [3.463190424260494, 0.24366018924781288, 7.639323721665121],
        ),
        (
            "noncentral_f",
            |r, s| r.noncentral_f(3.0.into(), 5.0.into(), 2.0.into(), s),
            [0.0705956068262749, 2.602256895300544, 1.6826211601129815],
        ),
        (
            "standard_t",
            |r, s| r.standard_t(3.0.into(), s),
            [1.0627907924956723, 0.5655301444869792, 1.3531053404993223],
        ),
        (
            "vonmises",
            |r, s| r.vonmises(0.5.into(), 2.0.into(), s),
            [0.2831394015537594, 0.8175924612788799, 0.9349722614718843],
        ),
        (
            "pareto",
            |r, s| r.pareto(3.0.into(), s),
            [0.07343761092638368, 0.3831769066011794, 0.2115772607908697],
        ),
        (
            "weibull",
            |r, s| r.weibull(1.5.into(), s),
            [0.35621074196128993, 0.9820181721167933, 0.6920947697947011],
        ),
        (
            "power",
            |r, s| r.power(3.0.into(), s),
            [0.576418125684325, 0.8536675533066941, 0.7592789438827448],
        ),
        (
            "laplace",
            |r, s| r.laplace(0.5.into(), 2.0.into(), s),
            [-1.4192374528020872, 1.0600033965707616, 0.2339780364804519],
        ),
        (
            "gumbel",
            |r, s| r.gumbel(0.5.into(), 2.0.into(), s),
            [3.5966982544247585, 0.5544363967649198, 1.6040971465128901],
        ),
        (
            "logistic",
            |r, s| r.logistic(0.5.into(), 2.0.into(), s),
            [
                -2.3803344986850177,
                1.4970171007365005,
                -0.0007781321769076976,
            ],
        ),
        (
            "rayleigh",
            |r, s| r.rayleigh(2.0.into(), s),
            [1.3041431136757349, 2.7901955183754787, 2.1461949515014065],
        ),
        (
            "wald",
            |r, s| r.wald(1.0.into(), 2.0.into(), s),
            [0.7176089662528709, 2.2683654872695915, 0.6040029164104698],
        ),
        (
            "triangular",
            |r, s| r.triangular(0.1.into(), 1.3.into(), 3.7.into(), s),
            [1.0095955285932394, 1.893074373911352, 1.4959055521646691],
        ),
    ];
    for (name, draw, want) in cases {
        let got = f64s(&draw(&mut RandomState::new(1234), Some(&[3])).unwrap());
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-13 * w.abs(), "{name}: {got:?}");
        }
    }
}

#[test]
fn integer_distributions_match_numpy() {
    let cases: &[(&str, Draw, [i64; 5])] = &[
        (
            "tomaxint",
            |r, s| r.tomaxint(s),
            [
                1766455142220263785,
                5737940601130642970,
                4037325772734181050,
                7243654400118090748,
                7194007032941931864,
            ],
        ),
        ("poisson", |r, s| r.poisson(3.0.into(), s), [3, 3, 6, 2, 4]),
        (
            "poisson",
            |r, s| r.poisson(50.0.into(), s),
            [43, 49, 56, 45, 47],
        ),
        (
            "negative_binomial",
            |r, s| r.negative_binomial(5.0.into(), 0.3.into(), s),
            [11, 9, 14, 19, 20],
        ),
        ("zipf", |r, s| r.zipf(2.0.into(), s), [1, 1, 4, 1, 1]),
        (
            "geometric",
            |r, s| r.geometric(0.1.into(), s),
            [3, 10, 6, 15, 15],
        ),
        (
            "geometric",
            |r, s| r.geometric(0.6.into(), s),
            [1, 2, 1, 2, 2],
        ),
        (
            "logseries",
            |r, s| r.logseries(0.8.into(), s),
            [4, 3, 1, 4, 1],
        ),
        (
            "binomial",
            |r, s| r.binomial(10_i64.into(), 0.3.into(), s),
            [2, 3, 3, 4, 4],
        ),
        (
            "binomial",
            |r, s| r.binomial(1000_i64.into(), 0.4.into(), s),
            [389, 395, 392, 387, 367],
        ),
        (
            "binomial",
            |r, s| r.binomial(1000_i64.into(), 0.9.into(), s),
            [904, 900, 894, 905, 883],
        ),
        (
            "hypergeometric",
            |r, s| r.hypergeometric(10_i64.into(), 5_i64.into(), 7_i64.into(), s),
            [5, 4, 5, 4, 4],
        ),
        (
            "hypergeometric",
            |r, s| r.hypergeometric(20_i64.into(), 5000_i64.into(), 4000_i64.into(), s),
            [11, 16, 14, 15, 14],
        ),
    ];
    for (name, draw, want) in cases {
        let got = i64s(&draw(&mut RandomState::new(1234), Some(&[5])).unwrap());
        assert_eq!(got, want, "{name}");
    }
}

#[test]
fn mt19937_seeding_jumps_and_state_match_numpy() {
    let mut mt = Mt19937::from_u64(42);
    let (key, pos) = mt.state();
    assert_eq!(
        (&key[..3], key[623], pos),
        (&[2147483648, 2669555309, 2046530742][..], 96769712, 623)
    );
    let raw = mt.random_raw(&[3]).unwrap();
    assert_eq!(
        raw.to_vec::<u64>().unwrap(),
        [2327846034, 3904886566, 2661450408]
    );
    assert_eq!(Mt19937::from_u64(42).next_u64(), 9998022590058190630);

    let jumped = Mt19937::from_u64(42).jumped(1);
    let (key, pos) = jumped.state();
    let sum: u64 = key.iter().map(|&k| u64::from(k)).sum();
    assert_eq!(
        (&key[..3], sum, pos),
        (&[3708668943, 3434151426, 497921267][..], 1315958691946, 588)
    );

    let mut by_array = RandomState::from_seed_array(&[1, 2, 3]).unwrap();
    assert_eq!(
        f64s(&by_array.random_sample(Some(&[2])).unwrap()),
        [0.6098612722867289, 0.8866970434146851]
    );
    assert!(RandomState::from_seed_array(&[]).is_err());

    let mut copy = Mt19937::from_seed(0);
    let (key, pos) = mt.state();
    copy.set_state(key, pos).unwrap();
    assert_eq!(copy.next_u32(), mt.next_u32());
    assert!(copy.set_state(&[0; 624], 625).is_err() && copy.set_state(&[0; 3], 0).is_err());
}

#[test]
fn generator_on_mt19937_matches_numpy() {
    let mut g = Generator::new(Mt19937::from_u64(42));
    assert_eq!(
        f64s(&g.random(&[2], DType::F64).unwrap()),
        [0.5419938930062744, 0.6196672126927824]
    );
    let f = g.random(&[3], DType::F32).unwrap();
    assert_eq!(
        f.to_vec::<f32>().unwrap(),
        [0.05736977, 0.756525, 0.8119036]
    );
    let k = g.integers(
        0_i64.into(),
        Some(1000_i64.into()),
        Some(&[4]),
        DType::I64,
        false,
    );
    assert_eq!(i64s(&k.unwrap()), [348, 860, 817, 627]);
    assert_eq!(g.bytes(5), [180, 17, 176, 17, 15]);
    let kids = Generator::new(Mt19937::from_u64(42)).spawn(1);
    assert!(matches!(kids[0].rng, BitGenerator::Mt19937(_)));
}

#[test]
fn the_cached_normal_draw_survives_other_draws() {
    let mut r = RandomState::new(7);
    assert_eq!(
        f64s(&r.random_sample(Some(&[1])).unwrap()),
        [0.07630828937395717]
    );
    close(
        &f64s(&r.standard_normal(Some(&[3])).unwrap()),
        &[-0.3206032549443759, 1.4570832287334776, 0.09316606097975175],
    );
    assert!(r.gauss.is_some());
    let k = r.randint(0_i64.into(), Some(100_i64.into()), Some(&[3]), DType::I64);
    assert_eq!(i64s(&k.unwrap()), [42, 90, 8]);
    close(
        &f64s(&r.normal(0.0.into(), 1.0.into(), Some(&[2])).unwrap()),
        &[3.200914709117712, 2.025771524137035],
    );
}

#[test]
fn randint_dtypes_match_numpy() {
    let draw = |low: i64, high: i64, dtype| {
        let a = RandomState::new(5).randint(low.into(), Some(high.into()), Some(&[6]), dtype);
        let a = a.unwrap();
        assert_eq!(a.dtype(), dtype);
        i64s(&a.astype(DType::I64).unwrap())
    };
    assert_eq!(draw(-5, 100, DType::I8), [94, 6, 79, 51, 73, 67]);
    assert_eq!(draw(0, 256, DType::U8), [99, 139, 212, 56, 206, 72]);
    assert_eq!(draw(-300, 300, DType::I16), [-88, -94, 244, -91, -65, -182]);
    assert_eq!(
        draw(0, 65536, DType::U16),
        [35683, 14548, 18638, 3616, 20463, 57064]
    );
    assert_eq!(
        draw(-5, 70000, DType::I32),
        [35678, 18633, 20458, 5515, 59460, 33795]
    );
    assert_eq!(
        draw(0, 4294967296, DType::U32),
        [
            953453411, 236996814, 3739766767, 3570525885, 887852006, 1562238070
        ]
    );
    assert_eq!(
        draw(-5, 1099511627776, DType::I64),
        [
            34745516767,
            993841416121,
            680694927051,
            34320314567,
            347116992534,
            190020264136
        ]
    );
    assert_eq!(
        draw(0, 8589934592, DType::U64),
        [
            4531964110, 7865493181, 1562238070, 4206684233, 385778404, 5998938046
        ]
    );
    assert_eq!(draw(0, 2, DType::Bool), [1, 1, 0, 0, 0, 1]);
}

#[test]
fn permutations_and_choice_match_numpy() {
    let rs = || RandomState::new(3);
    assert_eq!(
        i64s(&rs().permutation_range(6).unwrap()),
        [3, 5, 4, 1, 0, 2]
    );
    let a = Array::from_vec((0..6i64).collect(), &[3, 2]).unwrap();
    assert_eq!(i64s(&rs().permutation(&a).unwrap()), [2, 3, 0, 1, 4, 5]);
    let p = Array::from_vec(vec![0.1, 0.2, 0.3, 0.4], &[4]).unwrap();
    let pick = |n, k: usize, replace, p| i64s(&rs().choice_range(n, &[k], replace, p).unwrap());
    assert_eq!(pick(100, 4, true, None), [24, 3, 56, 72]);
    assert_eq!(pick(100, 4, false, None), [93, 67, 6, 64]);
    assert_eq!(pick(4, 5, true, Some(&p)), [2, 3, 1, 2, 3]);
    assert_eq!(pick(4, 4, false, Some(&p)), [2, 3, 1, 0]);
    let p = Array::from_vec(vec![0.2, 0.3, 0.5], &[3]).unwrap();
    assert_eq!(
        i64s(&rs().multinomial(20, &p, Some(&[2])).unwrap()),
        [4, 7, 9, 3, 6, 11]
    );
    close(
        &f64s(&rs().dirichlet(&p, None).unwrap()),
        &[
            0.030147753557011662,
            0.009700546929021277,
            0.9601516995139671,
        ],
    );
}

#[test]
fn bad_parameters_are_numpys_errors() {
    let mut r = RandomState::new(0);
    let nan = Array::from_vec(vec![f64::NAN], &[1]).unwrap();
    let two = Array::from_vec(vec![0.0, 1.0], &[2]).unwrap();
    let state = r.generator.rng.clone();
    for (got, want) in [
        (r.normal(0.0.into(), (-0.0).into(), None), "scale < 0"),
        (r.beta(0.0.into(), 1.0.into(), None), "a <= 0"),
        (r.poisson((-1.0).into(), None), "lam < 0 or lam is NaN"),
        (r.zipf((&nan).into(), None), "a <= 1 or a contains NaNs"),
        (r.binomial((-1_i64).into(), 0.5.into(), None), "n < 0"),
        (
            r.binomial(1_i64.into(), 1.5.into(), None),
            "p < 0, p > 1 or p is NaN",
        ),
        (
            r.hypergeometric(1_i64.into(), 1_i64.into(), 5_i64.into(), None),
            "ngood + nbad < nsample",
        ),
        (
            r.triangular(2.0.into(), 1.0.into(), 3.0.into(), None),
            "left > mode",
        ),
        (r.randint(0_i64.into(), None, None, DType::I64), "high <= 0"),
        (
            r.randint(0_i64.into(), Some(300_i64.into()), None, DType::U8),
            "high is out of bounds for uint8",
        ),
        (
            r.choice_range(3, &[4], false, None),
            "Cannot take a larger sample than population when 'replace=False'",
        ),
        (
            r.choice_range(2, &[1], true, Some(&two.broadcast_to(&[2, 2]).unwrap())),
            "'p' must be 1-dimensional",
        ),
        (r.multinomial(-1, &two, None), "n < 0"),
        (r.dirichlet(&two, None), "alpha <= 0"),
        (
            r.normal((&two).into(), 1.0.into(), Some(&[1])),
            "Output size (1,) is not compatible with broadcast dimensions of inputs (2,).",
        ),
    ] {
        assert_eq!(got.unwrap_err(), Error::Value(want.into()));
    }
    assert_eq!(
        r.uniform(0.0.into(), f64::INFINITY.into(), None)
            .unwrap_err(),
        Error::Overflow
    );
    assert_eq!(r.generator.rng, state, "a rejected call draws nothing");
}

#[test]
fn multivariate_normal_shapes_and_psd() {
    let mean = Array::from_vec(vec![1.0, 2.0], &[2]).unwrap();
    let cov = |v: [f64; 4]| Array::from_vec(v.to_vec(), &[2, 2]).unwrap();
    let mut r = RandomState::new(0);
    let (x, psd) = r
        .multivariate_normal(&mean, &cov([2.0, 0.5, 0.5, 1.0]), Some(&[3, 4]), 1e-8)
        .unwrap();
    assert!(x.shape() == [3, 4, 2] && psd);
    let (_, psd) = r
        .multivariate_normal(&mean, &cov([1.0, 2.0, 2.0, 1.0]), None, 1e-8)
        .unwrap();
    assert!(!psd);
    assert!(
        r.multivariate_normal(&cov([0.0; 4]), &mean, None, 1e-8)
            .is_err()
    );
}
