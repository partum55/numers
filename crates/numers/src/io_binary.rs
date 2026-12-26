//! Arrays from raw bytes and back: `numpy.frombuffer`, `numpy.fromfile` and `ndarray.tofile`.
//!
//! Bytes are in native order, elements in C order, as NumPy reads and writes them.
#![forbid(unsafe_code)]

use std::io::{Read, Write};
use std::ops::Range;
use std::sync::Arc;

use crate::array::Array;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::io_text::{format_printf, fromstring, scalar_str};
use crate::kernels::complex::Complex;
use crate::kernels::element::RawBool;
use crate::storage::Storage;

pub(crate) fn io_err(e: std::io::Error) -> Error {
    match e.kind() {
        std::io::ErrorKind::OutOfMemory => Error::Memory(e.to_string()),
        _ => Error::Io(e.to_string()),
    }
}

fn decode_as<T: crate::dtype::Item, const N: usize>(
    bytes: &[u8],
    f: fn([u8; N]) -> T,
) -> Result<Array> {
    let v: Vec<T> = bytes.as_chunks::<N>().0.iter().map(|&c| f(c)).collect();
    let n = v.len();
    Array::from_vec(v, &[n])
}

fn split<const N: usize, const H: usize>(b: [u8; N]) -> ([u8; H], [u8; H]) {
    let (re, im) = b.split_at(H);
    (re.try_into().expect("half"), im.try_into().expect("half"))
}

/// A 1-d array of the elements in `bytes`, whose length must be a multiple of the item size.
pub(crate) fn decode(bytes: &[u8], dtype: DType) -> Result<Array> {
    if !bytes.len().is_multiple_of(dtype.size()) {
        return Err(Error::InvalidValue);
    }
    if !dtype.is_numeric() {
        return Array::from_bytes(dtype, &[bytes.len() / dtype.size()], bytes);
    }
    match dtype {
        DType::Bool => decode_as(bytes, |[b]: [u8; 1]| RawBool(b)),
        DType::I8 => decode_as(bytes, i8::from_ne_bytes),
        DType::U8 => decode_as(bytes, u8::from_ne_bytes),
        DType::I16 => decode_as(bytes, i16::from_ne_bytes),
        DType::U16 => decode_as(bytes, u16::from_ne_bytes),
        DType::I32 => decode_as(bytes, i32::from_ne_bytes),
        DType::U32 => decode_as(bytes, u32::from_ne_bytes),
        DType::I64 => decode_as(bytes, i64::from_ne_bytes),
        DType::U64 => decode_as(bytes, u64::from_ne_bytes),
        DType::F16 => decode_as(bytes, |b: [u8; 2]| {
            crate::half::f16::from_bits(u16::from_ne_bytes(b))
        }),
        DType::F32 => decode_as(bytes, f32::from_ne_bytes),
        DType::F64 => decode_as(bytes, f64::from_ne_bytes),
        DType::C64 => decode_as(bytes, |b: [u8; 8]| {
            let (re, im) = split::<8, 4>(b);
            Complex::new(f32::from_ne_bytes(re), f32::from_ne_bytes(im))
        }),
        DType::C128 => decode_as(bytes, |b: [u8; 16]| {
            let (re, im) = split::<16, 8>(b);
            Complex::new(f64::from_ne_bytes(re), f64::from_ne_bytes(im))
        }),
        crate::dtype::not_numeric!() => unreachable!("rejected above"),
    }
}

fn encode_as<T: crate::dtype::Item, const N: usize>(a: &Array, f: fn(T) -> [u8; N]) -> Vec<u8> {
    let v = a.to_vec::<T>().expect("dtype matched by the caller");
    v.into_iter().flat_map(f).collect()
}

fn join<const N: usize, const H: usize>(re: [u8; H], im: [u8; H]) -> [u8; N] {
    let mut out = [0; N];
    out[..H].copy_from_slice(&re);
    out[H..].copy_from_slice(&im);
    out
}

/// The elements of `a` in C order as native-endian bytes.
pub(crate) fn encode(a: &Array) -> Result<Vec<u8>> {
    crate::memory::check(a.len(), a.itemsize().max(16))?;
    if a.dtype().is_vstring() {
        return Err(Error::value(
            "cannot write StringDType elements as raw bytes, which mean nothing without their array",
        ));
    }
    Ok(match a.dtype() {
        DType::Bool => encode_as(a, |b: RawBool| [b.0]),
        DType::I8 => encode_as(a, i8::to_ne_bytes),
        DType::U8 => encode_as(a, u8::to_ne_bytes),
        DType::I16 => encode_as(a, i16::to_ne_bytes),
        DType::U16 => encode_as(a, u16::to_ne_bytes),
        DType::I32 => encode_as(a, i32::to_ne_bytes),
        DType::U32 => encode_as(a, u32::to_ne_bytes),
        DType::I64 => encode_as(a, i64::to_ne_bytes),
        DType::U64 => encode_as(a, u64::to_ne_bytes),
        DType::F16 => encode_as(a, |x: crate::half::f16| x.to_bits().to_ne_bytes()),
        DType::F32 => encode_as(a, f32::to_ne_bytes),
        DType::F64 => encode_as(a, f64::to_ne_bytes),
        DType::C64 => encode_as(a, |z: Complex<f32>| {
            join::<8, 4>(z.re.to_ne_bytes(), z.im.to_ne_bytes())
        }),
        DType::C128 => encode_as(a, |z: Complex<f64>| {
            join::<16, 8>(z.re.to_ne_bytes(), z.im.to_ne_bytes())
        }),
        crate::dtype::not_numeric!() => a.try_element_bytes()?.concat(),
    })
}

/// The bytes `frombuffer` reads from a buffer of `len` bytes, as NumPy checks them.
fn span(len: usize, dtype: DType, count: Option<usize>, offset: usize) -> Result<Range<usize>> {
    let size = dtype.size();
    if size == 0 || offset > len {
        return Err(Error::InvalidValue);
    }
    let avail = len - offset;
    let n = match count {
        None if !avail.is_multiple_of(size) => return Err(Error::InvalidValue),
        None => avail / size,
        Some(n) => n,
    };
    let bytes = n.checked_mul(size).ok_or(Error::Overflow)?;
    if bytes > avail {
        return Err(Error::LengthMismatch {
            data: avail / size,
            shape: n,
        });
    }
    Ok(offset..offset + bytes)
}

/// `numpy.frombuffer`: `count` elements (all if `None`) of `dtype` from `buf`, starting
/// `offset` bytes in. The bytes are copied; see [`frombuffer_owned`] to avoid the copy.
pub fn frombuffer(buf: &[u8], dtype: DType, count: Option<usize>, offset: usize) -> Result<Array> {
    decode(&buf[span(buf.len(), dtype, count, offset)?], dtype)
}

/// [`frombuffer`] on a buffer it takes over: without a copy when the elements are aligned in it,
/// read-only like NumPy's view of a buffer, and with a copy otherwise.
pub fn frombuffer_owned(
    buf: Vec<u8>,
    dtype: DType,
    count: Option<usize>,
    offset: usize,
) -> Result<Array> {
    let range = span(buf.len(), dtype, count, offset)?;
    let aligned = (buf.as_ptr() as usize + offset).is_multiple_of(dtype.align());
    if !aligned || range.is_empty() {
        return decode(&buf[range], dtype);
    }
    let n = range.len() / dtype.size();
    let storage = Arc::new(Storage::from_vec(buf));
    Array::new(
        storage,
        offset,
        dtype,
        &[n],
        &[dtype.size() as isize],
        false,
    )
}

/// `numpy.fromfile`: binary elements when `sep` is empty, else text elements between `sep`.
/// `offset` bytes are skipped first, in binary mode only, as in NumPy. A short read in binary
/// mode gives the whole elements there are.
pub fn fromfile(
    mut r: impl Read,
    dtype: DType,
    count: Option<usize>,
    sep: &str,
    offset: usize,
) -> Result<Array> {
    if !sep.is_empty() {
        if offset != 0 {
            return Err(Error::InvalidValue);
        }
        let mut text = String::new();
        r.read_to_string(&mut text).map_err(io_err)?;
        return fromstring(&text, dtype, count, sep);
    }
    if dtype.size() == 0 {
        return Err(Error::InvalidValue);
    }
    std::io::copy(&mut (&mut r).take(offset as u64), &mut std::io::sink()).map_err(io_err)?;
    let mut bytes = Vec::new();
    match count {
        Some(n) => {
            let want = n.checked_mul(dtype.size()).ok_or(Error::Overflow)?;
            r.take(want as u64).read_to_end(&mut bytes)
        }
        None => r.read_to_end(&mut bytes),
    }
    .map_err(io_err)?;
    bytes.truncate(bytes.len() - bytes.len() % dtype.size());
    decode(&bytes, dtype)
}

/// `ndarray.tofile`: the elements in C order, as raw bytes when `sep` is empty, else as text
/// joined by `sep`, each written with the printf-style `format` or, if it is empty, as `str`.
pub fn tofile(mut w: impl Write, a: &Array, sep: &str, format: &str) -> Result<()> {
    if sep.is_empty() {
        return w.write_all(&encode(a)?).map_err(io_err);
    }
    let flat = a.try_copy(crate::layout::Order::C)?;
    // Text is written as it is; `format` can only say so again.
    let quad = a.dtype().native() == DType::F128;
    let text = (matches!(a.dtype(), DType::Str(_)) || quad) && matches!(format, "" | "%s");
    let mut strings = match (text, quad) {
        (true, true) => flat.astype(DType::Str(48))?.to_strings()?,
        (true, false) => flat.to_strings()?,
        _ => Vec::new(),
    }
    .into_iter();
    if !text && !a.dtype().is_time() {
        a.dtype().numeric("writing as text")?;
    }
    let mut out = String::new();
    for i in 0..flat.len() {
        if i > 0 {
            out.push_str(sep);
        }
        if let Some(s) = strings.next() {
            out.push_str(&s);
            continue;
        }
        let x = flat.item_flat(i)?;
        out += &if format.is_empty() {
            scalar_str(x)
        } else {
            format_printf(format, &[x])?
        };
    }
    // NumPy writes text files in ASCII.
    if let Some(at) = out.chars().position(|c| !c.is_ascii()) {
        return Err(Error::Codec {
            encode: true,
            encoding: "ascii",
            input: out.chars().map(u32::from).collect(),
            start: at,
            end: at + 1,
            reason: "ordinal not in range(128)".into(),
        });
    }
    w.write_all(out.as_bytes()).map_err(io_err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Scalar;

    #[test]
    fn bytes_round_trip_every_dtype() {
        for dtype in [
            DType::Bool,
            DType::I8,
            DType::U16,
            DType::I32,
            DType::U64,
            DType::F16,
            DType::F32,
            DType::F64,
            DType::C64,
            DType::C128,
        ] {
            let a = Array::ones(dtype, &[2, 3], crate::Order::F).unwrap();
            let b = frombuffer(&encode(&a).unwrap(), dtype, None, 0).unwrap();
            assert_eq!(b.shape(), &[6]);
            assert_eq!(b.item_flat(5).unwrap(), Scalar::one(dtype).unwrap());
        }
    }

    #[test]
    fn frombuffer_checks_sizes() {
        let buf = [0u8; 10];
        assert!(frombuffer(&buf, DType::I32, None, 0).is_err());
        assert_eq!(frombuffer(&buf, DType::I32, None, 2).unwrap().len(), 2);
        assert_eq!(frombuffer(&buf, DType::I16, Some(2), 1).unwrap().len(), 2);
        assert!(frombuffer(&buf, DType::I16, Some(6), 0).is_err());
        assert!(frombuffer(&buf, DType::I8, None, 11).is_err());
    }

    #[test]
    fn owned_buffer_is_not_copied_when_aligned() {
        let bytes: Vec<u8> = 7.5f64.to_ne_bytes().repeat(3);
        let ptr = bytes.as_ptr() as usize;
        let a = frombuffer_owned(bytes, DType::U8, None, 8).unwrap();
        assert_eq!(a.as_ptr() as usize, ptr + 8);
        assert!(!a.is_writeable());
        assert_eq!(a.len(), 16);
    }

    #[test]
    fn file_modes() {
        let a = Array::from_vec(vec![1.5f64, -2.0, 3.25], &[3]).unwrap();
        let mut bin = Vec::new();
        tofile(&mut bin, &a, "", "").unwrap();
        let b = fromfile(&bin[..], DType::F64, None, "", 8).unwrap();
        assert_eq!(b.to_vec::<f64>().unwrap(), vec![-2.0, 3.25]);

        let mut text = Vec::new();
        tofile(&mut text, &a, ", ", "").unwrap();
        assert_eq!(String::from_utf8(text.clone()).unwrap(), "1.5, -2.0, 3.25");
        let c = fromfile(&text[..], DType::F64, None, ",", 0).unwrap();
        assert_eq!(c.to_vec::<f64>().unwrap(), vec![1.5, -2.0, 3.25]);

        let mut fixed = Vec::new();
        tofile(&mut fixed, &a, " ", "%.1f").unwrap();
        assert_eq!(String::from_utf8(fixed).unwrap(), "1.5 -2.0 3.2");
    }
}
