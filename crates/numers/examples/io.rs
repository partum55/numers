//! Saving and loading arrays: NumPy's `.npy` and `.npz` files, and plain text.
//!
//! Everything here reads and writes any `std::io` reader or writer. Files written here load in
//! NumPy (`np.load`, `np.loadtxt`), and the other way round.
//!
//! Run with `cargo run -p numers --example io`.

use std::error::Error;
use std::fs::File;
use std::io::{BufReader, BufWriter, Cursor};

use numers::io_npz::{list_npz, load_npz, savez_compressed};
use numers::io_text::{Fmt, LoadTxt, SaveTxt, loadtxt, savetxt};
use numers::{Array, DType, read_npy, write_npy};

fn main() -> Result<(), Box<dyn Error>> {
    let dir = std::env::temp_dir().join("numers-io-example");
    std::fs::create_dir_all(&dir)?;
    let a = Array::from_vec(vec![1.5_f64, 2.5, 3.5, 4.5, 5.5, 6.5], &[2, 3])?;

    // .npy: one array per file, as `np.save` / `np.load`.
    let path = dir.join("a.npy");
    write_npy(&mut BufWriter::new(File::create(&path)?), &a)?;
    let back = read_npy(&mut BufReader::new(File::open(&path)?))?;
    assert_eq!(
        (back.shape(), back.to_vec::<f64>()),
        (a.shape(), a.to_vec::<f64>())
    );
    println!("wrote and read {}", path.display());

    // .npz: several named arrays in one ZIP file, as `np.savez_compressed`.
    let labels = Array::from_vec(vec![0_i64, 1, 1], &[3])?;
    let mut zip = Cursor::new(Vec::new()); // a file works the same
    savez_compressed(&mut zip, &[("features", &a), ("labels", &labels)])?;
    assert_eq!(
        list_npz(Cursor::new(zip.get_ref()))?,
        ["features", "labels"]
    );
    for (name, arr) in load_npz(Cursor::new(zip.get_ref()))? {
        println!("{name}: shape {:?}, dtype {:?}", arr.shape(), arr.dtype());
    }

    // Text, as `np.savetxt(f, a, fmt="%.2f", delimiter=",")` and `np.loadtxt`.
    let mut csv = Vec::new();
    let opts = SaveTxt {
        fmt: Fmt::Str("%.2f".into()),
        delimiter: ",".into(),
        header: "x,y,z".into(),
        ..Default::default()
    };
    savetxt(&mut csv, &a, &opts)?;
    assert_eq!(
        String::from_utf8(csv.clone())?,
        "# x,y,z\n1.50,2.50,3.50\n4.50,5.50,6.50\n"
    );

    let read = loadtxt(
        csv.as_slice(),
        &LoadTxt {
            delimiter: Some(",".into()),
            dtype: DType::F32,
            ..Default::default()
        },
    )?;
    assert_eq!(
        read.to_vec::<f32>(),
        Some(vec![1.5, 2.5, 3.5, 4.5, 5.5, 6.5])
    );
    Ok(())
}
