//! Track C I/O against files and text NumPy produced (`data/gen_track_c_cases.py`).

mod track_c_io {
    use std::fs::File;
    use std::path::PathBuf;

    use numers::io_npz::{NpzReader, list_npz, load_npz, savez, savez_compressed};
    use numers::io_text::{Fmt, LoadTxt, SaveTxt, format_printf, loadtxt, savetxt};
    use numers::{Array, Complex, DType, Order, Scalar};

    fn data(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data/track_c")
            .join(name)
    }

    fn check_numpy_arrays(z: &mut NpzReader<File>) {
        assert_eq!(z.names(), ["a", "b", "c", "d", "e"]);
        let a = z.get("a").unwrap();
        assert_eq!(a.shape(), &[2, 3]);
        assert_eq!(
            a.to_vec::<f64>().unwrap(),
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        );
        let b = z.get("b.npy").unwrap();
        assert!(b.is_f_contiguous() && !b.is_c_contiguous());
        assert_eq!(b.to_vec::<i32>().unwrap(), vec![0, 1, 2, 3, 4, 5]);
        let c = z.get("c").unwrap();
        assert_eq!(c.ndim(), 0);
        assert_eq!(
            c.get_scalar(&[]).unwrap(),
            Scalar::C128(Complex::new(1.0, 2.0))
        );
        let d = z.get("d").unwrap();
        assert_eq!(d.dtype(), DType::Bool);
        assert_eq!(d.item_flat(1).unwrap(), Scalar::Bool(false));
        let e = z.get("e").unwrap();
        assert_eq!((e.dtype(), e.shape()), (DType::U16, &[0usize, 3][..]));
    }

    #[test]
    fn reads_numpy_savez() {
        for name in ["savez.npz", "savez_compressed.npz"] {
            let mut z = NpzReader::new(File::open(data(name)).unwrap()).unwrap();
            check_numpy_arrays(&mut z);
        }
    }

    #[test]
    fn writes_what_it_reads() {
        let a = Array::from_vec((0..24).map(|i| i as f32).collect(), &[2, 3, 4]).unwrap();
        let t = a.t();
        for compress in [false, true] {
            let mut buf = Vec::new();
            let arrays = [("x", &a), ("x_t", &t)];
            if compress {
                savez_compressed(&mut buf, &arrays).unwrap();
            } else {
                savez(&mut buf, &arrays).unwrap();
            }
            assert_eq!(list_npz(std::io::Cursor::new(&buf)).unwrap(), ["x", "x_t"]);
            let got = load_npz(std::io::Cursor::new(&buf)).unwrap();
            assert_eq!(got[0].1.to_vec::<f32>(), a.to_vec::<f32>());
            assert_eq!(got[1].1.shape(), &[4, 3, 2]);
            assert_eq!(got[1].1.to_vec::<f32>(), t.to_vec::<f32>());
            if let Some(dir) = std::env::var_os("TRACK_C_DUMP") {
                std::fs::write(
                    PathBuf::from(dir).join(format!("ours_{compress}.npz")),
                    &buf,
                )
                .unwrap();
            }
        }
    }

    #[test]
    fn printf_matches_python() {
        let cases = std::fs::read_to_string(data("printf.txt")).unwrap();
        let mut failures = Vec::new();
        for line in cases.lines() {
            let mut parts = line.splitn(3, '\t');
            let (fmt, value, want) = (
                parts.next().unwrap(),
                parts.next().unwrap(),
                parts.next().unwrap(),
            );
            let v: f64 = value.parse().unwrap();
            let got = format_printf(fmt, &[Scalar::F64(v)]).unwrap();
            if got != want {
                failures.push(format!("{fmt} % {value}: got {got:?}, want {want:?}"));
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    #[test]
    fn savetxt_matches_numpy() {
        let a = Array::from_vec(
            vec![1.5, -2.0, 1e-7, std::f64::consts::PI, 0.0, -1e20],
            &[2, 3],
        )
        .unwrap();
        let text = |a: &Array, o: &SaveTxt| {
            let mut out = Vec::new();
            savetxt(&mut out, a, o).unwrap();
            String::from_utf8(out).unwrap()
        };
        let want = |n: &str| std::fs::read_to_string(data(n)).unwrap();
        assert_eq!(text(&a, &SaveTxt::default()), want("savetxt_default.txt"));
        let cols = SaveTxt {
            fmt: Fmt::Columns(vec!["%d".into(), "%.3f".into(), "%g".into()]),
            delimiter: ",".into(),
            header: "x,y\nz".into(),
            footer: "end".into(),
            comments: "// ".into(),
            ..Default::default()
        };
        assert_eq!(text(&a, &cols), want("savetxt_cols.txt"));
        let z =
            Array::from_vec(vec![Complex::new(1.0, 2.0), Complex::new(-0.5, -1.0)], &[2]).unwrap();
        let fmt = SaveTxt {
            fmt: Fmt::Str("%.2f".into()),
            ..Default::default()
        };
        assert_eq!(text(&z, &fmt), want("savetxt_complex.txt"));
        // And back.
        let back = loadtxt(
            File::open(data("savetxt_default.txt")).unwrap(),
            &LoadTxt::default(),
        )
        .unwrap();
        assert_eq!(back.to_vec::<f64>(), a.to_vec::<f64>());
        assert_eq!(back.copy(Order::C).shape(), &[2, 3]);
    }
}
