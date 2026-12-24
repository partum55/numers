//! Random numbers that match NumPy's `default_rng` draw for draw.
//!
//! Run with `cargo run -p numers --example random`.

use numers::create::arange;
use numers::random::Param;
use numers::{DType, Generator, Pcg64, Scalar, SeedSequence};

fn main() -> numers::Result<()> {
    // `Generator::from_u64(42)` is `numpy.random.default_rng(42)`: a PCG64 seeded through
    // `SeedSequence(42)`. Same seed, same numbers as NumPy.
    let mut rng = Generator::from_u64(42);

    let u = rng.random(&[3], DType::F64)?;
    assert_eq!(
        u.to_vec::<f64>(),
        Some(vec![
            0.7739560485559633,
            0.4388784397520523,
            0.8585979199113825
        ])
    );

    // Distribution parameters are a number or an array (`Param`), broadcast against `size`.
    let normal = rng.normal(Param::Scalar(10.0), Param::Scalar(2.0), Some(&[2]))?;
    assert_eq!(
        normal.to_vec::<f64>(),
        Some(vec![11.881129432782428, 6.097929622692327])
    );

    // Integers in [0, 10), as `rng.integers(0, 10, size=5)`.
    let dice = rng.integers(
        0_i64.into(),
        Some(10_i64.into()),
        Some(&[5]),
        DType::I64,
        false,
    )?;
    assert_eq!(dice.to_vec::<i64>(), Some(vec![5, 9, 7, 7, 7]));

    // Three of 0..5 without replacement, as `rng.choice(5, 3, replace=False)`.
    let picked = rng.choice_range(5, &[3], false, None, true)?;
    assert_eq!(picked.to_vec::<i64>(), Some(vec![3, 2, 0]));

    // Shuffling works in place on the array (and on every view of it).
    let mut deck = arange(Scalar::I64(0), Scalar::I64(6), Scalar::I64(1), None)?;
    rng.shuffle(deck.writer().unwrap(), 0)?;
    assert_eq!(deck.to_vec::<i64>(), Some(vec![5, 0, 2, 4, 3, 1]));
    println!("shuffled: {:?}", deck.to_vec::<i64>().unwrap());

    // Independent streams for threads: `spawn` as in NumPy.
    let mut children = Generator::from_u64(42).spawn(2);
    let first = children[0].random(&[], DType::F64)?.get_scalar(&[])?;
    assert_eq!(first, Scalar::F64(0.9167441575549085));

    // The bit generator on its own gives raw 64-bit words, as `PCG64(42).random_raw()`.
    let mut bits = Pcg64::from_seed_sequence(SeedSequence::from_u64(42));
    assert_eq!(bits.next_u64(), 14276969152011380360);
    Ok(())
}
