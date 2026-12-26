//! NumPy's `.npz` archives, as `numpy.savez`, `numpy.savez_compressed` and `numpy.load` handle them:
//! a ZIP file of `.npy` entries, stored or deflated, with ZIP64 records where sizes need them.
#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::io::{Read, Seek, SeekFrom, Write};

use crate::array::Array;
use crate::error::{Error, Result};
use crate::io::{NpyError, read_npy, write_npy};
use crate::io_binary::io_err;

const LOCAL: u32 = 0x0403_4b50;
const CENTRAL: u32 = 0x0201_4b50;
const END: u32 = 0x0605_4b50;
const END64: u32 = 0x0606_4b50;
const LOCATOR64: u32 = 0x0706_4b50;
const ZIP64_EXTRA: u16 = 0x0001;
/// A 32-bit field that is in the ZIP64 extra instead.
const SAT32: u32 = u32::MAX;
const SAT16: u16 = u16::MAX;
/// The flag of an entry whose name is UTF-8.
const UTF8: u16 = 1 << 11;
/// 1980-01-01, the earliest date a ZIP file has.
const DOS_DATE: u16 = (1 << 5) | 1;

const fn crc_table() -> [u32; 256] {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

static CRC: [u32; 256] = crc_table();

/// The CRC-32 of ZIP files (IEEE 802.3).
fn crc32(data: &[u8]) -> u32 {
    !data.iter().fold(!0u32, |c, &b| {
        CRC[((c ^ u32::from(b)) & 0xFF) as usize] ^ (c >> 8)
    })
}

fn npy_err(name: &str, e: NpyError) -> Error {
    match e {
        NpyError::Array(e) => e,
        e => Error::Io(format!("{name}: {e}")),
    }
}

fn bad(msg: &str) -> Error {
    Error::Io(format!("bad .npz archive: {msg}"))
}

// Writing

/// Little-endian fields, appended.
trait Put {
    fn put16(&mut self, v: u16);
    fn put32(&mut self, v: u32);
    fn put64(&mut self, v: u64);
}

impl Put for Vec<u8> {
    fn put16(&mut self, v: u16) {
        self.extend(v.to_le_bytes());
    }
    fn put32(&mut self, v: u32) {
        self.extend(v.to_le_bytes());
    }
    fn put64(&mut self, v: u64) {
        self.extend(v.to_le_bytes());
    }
}

/// A 32-bit field, or [`SAT32`] with `v` pushed to `zip64` if it does not fit.
fn field32(v: u64, zip64: &mut Vec<u64>) -> u32 {
    match u32::try_from(v) {
        Ok(v) if v != SAT32 => v,
        _ => {
            zip64.push(v);
            SAT32
        }
    }
}

fn extra(zip64: &[u64]) -> Vec<u8> {
    let mut e = Vec::new();
    if !zip64.is_empty() {
        e.put16(ZIP64_EXTRA);
        e.put16(8 * zip64.len() as u16);
        zip64.iter().for_each(|&v| e.put64(v));
    }
    e
}

struct Written {
    name: String,
    method: u16,
    crc: u32,
    size: u64,
    csize: u64,
    offset: u64,
}

/// The fixed fields shared by local and central headers, from "version needed" to the name length.
fn common(h: &mut Vec<u8>, e: &Written, zip64: bool, sizes: [u32; 2]) {
    h.put16(if zip64 { 45 } else { 20 });
    h.put16(if e.name.is_ascii() { 0 } else { UTF8 });
    h.put16(e.method);
    h.put16(0);
    h.put16(DOS_DATE);
    h.put32(e.crc);
    h.put32(sizes[1]);
    h.put32(sizes[0]);
    h.put16(e.name.len() as u16);
}

fn write_zip(mut w: impl Write, arrays: &[(&str, &Array)], deflate: bool) -> Result<()> {
    let mut seen = HashSet::new();
    let mut entries = Vec::with_capacity(arrays.len());
    let mut at = 0u64;
    let emit = |w: &mut dyn Write, bytes: &[u8], at: &mut u64| -> Result<()> {
        w.write_all(bytes).map_err(io_err)?;
        *at += bytes.len() as u64;
        Ok(())
    };
    for &(key, a) in arrays {
        let name = format!("{key}.npy");
        if !seen.insert(name.clone()) || name.len() > usize::from(SAT16) {
            return Err(Error::InvalidValue);
        }
        // ponytail: each entry is built whole in memory; stream it if multi-GiB entries matter.
        let mut npy = Vec::new();
        write_npy(&mut npy, a).map_err(io_err)?;
        let data = if deflate {
            miniz_oxide::deflate::compress_to_vec(&npy, 6)
        } else {
            npy.clone()
        };
        let e = Written {
            name,
            method: if deflate { 8 } else { 0 },
            crc: crc32(&npy),
            size: npy.len() as u64,
            csize: data.len() as u64,
            offset: at,
        };
        let mut zip64 = Vec::new();
        let mut sizes = [field32(e.size, &mut zip64), field32(e.csize, &mut zip64)];
        if !zip64.is_empty() {
            // A local ZIP64 extra holds both sizes, so both header fields defer to it.
            zip64 = vec![e.size, e.csize];
            sizes = [SAT32; 2];
        }
        let ext = extra(&zip64);
        let mut h = Vec::with_capacity(30 + e.name.len() + ext.len());
        h.put32(LOCAL);
        common(&mut h, &e, !zip64.is_empty(), sizes);
        h.put16(ext.len() as u16);
        h.extend(e.name.as_bytes());
        h.extend(ext);
        emit(&mut w, &h, &mut at)?;
        emit(&mut w, &data, &mut at)?;
        entries.push(e);
    }

    let cd_start = at;
    let mut cd = Vec::new();
    for e in &entries {
        let mut zip64 = Vec::new();
        let sizes = [field32(e.size, &mut zip64), field32(e.csize, &mut zip64)];
        let offset = field32(e.offset, &mut zip64);
        let ext = extra(&zip64);
        cd.put32(CENTRAL);
        cd.put16(if zip64.is_empty() { 20 } else { 45 });
        common(&mut cd, e, !zip64.is_empty(), sizes);
        cd.put16(ext.len() as u16);
        cd.extend([0; 10]); // Comment length, disk, internal and external attributes.
        cd.put32(offset);
        cd.extend(e.name.as_bytes());
        cd.extend(ext);
    }
    emit(&mut w, &cd, &mut at)?;

    let n = entries.len() as u64;
    let cd_size = cd.len() as u64;
    let mut end = Vec::new();
    let mut big = Vec::new();
    let fields = [field32(cd_size, &mut big), field32(cd_start, &mut big)];
    let count = u16::try_from(n).ok().filter(|&c| c != SAT16);
    if count.is_none() || !big.is_empty() {
        end.put32(END64);
        end.put64(44);
        end.put16(45);
        end.put16(45);
        end.put32(0);
        end.put32(0);
        end.put64(n);
        end.put64(n);
        end.put64(cd_size);
        end.put64(cd_start);
        end.put32(LOCATOR64);
        end.put32(0);
        end.put64(at);
        end.put32(1);
    }
    end.put32(END);
    end.put32(0);
    let count = count.unwrap_or(SAT16);
    end.put16(count);
    end.put16(count);
    end.put32(fields[0]);
    end.put32(fields[1]);
    end.put16(0);
    emit(&mut w, &end, &mut at)
}

/// `numpy.savez`: each array as the stored entry `<name>.npy`. Names must be distinct.
pub fn savez(w: impl Write, arrays: &[(&str, &Array)]) -> Result<()> {
    write_zip(w, arrays, false)
}

/// `numpy.savez_compressed`: like [`savez`], each entry deflated.
pub fn savez_compressed(w: impl Write, arrays: &[(&str, &Array)]) -> Result<()> {
    write_zip(w, arrays, true)
}

// Reading

/// Little-endian fields read from the front of a slice.
struct Cursor<'a>(&'a [u8]);

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.0.len() < n {
            return Err(bad("truncated record"));
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(
            self.take(2)?.try_into().expect("2 bytes"),
        ))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("4 bytes"),
        ))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }
}

#[derive(Clone, Debug)]
struct Entry {
    name: String,
    method: u16,
    crc: u32,
    size: u64,
    csize: u64,
    offset: u64,
}

/// A `.npz` archive opened for reading entries one at a time, as `numpy.load` gives an `NpzFile`.
///
/// Sizes, checksums and offsets are taken from the central directory, so local headers that
/// defer them (ZIP64 placeholders, data descriptors) are read correctly.
pub struct NpzReader<R> {
    r: R,
    len: u64,
    entries: Vec<Entry>,
}

fn read_at(r: &mut (impl Read + Seek), at: u64, n: u64, len: u64) -> Result<Vec<u8>> {
    if at.checked_add(n).is_none_or(|end| end > len) {
        return Err(bad("record past the end of the file"));
    }
    r.seek(SeekFrom::Start(at)).map_err(io_err)?;
    let mut buf = vec![0; n as usize];
    r.read_exact(&mut buf).map_err(io_err)?;
    Ok(buf)
}

impl<R: Read + Seek> NpzReader<R> {
    /// Reads the central directory of the archive in `r`.
    pub fn new(mut r: R) -> Result<Self> {
        let len = r.seek(SeekFrom::End(0)).map_err(io_err)?;
        let tail_len = len.min(22 + 0xFFFF);
        let tail = read_at(&mut r, len - tail_len, tail_len, len)?;
        let at = (0..tail.len().saturating_sub(21))
            .rev()
            .find(|&i| {
                tail[i..i + 4] == END.to_le_bytes()
                    && i + 22 + usize::from(u16::from_le_bytes([tail[i + 20], tail[i + 21]]))
                        == tail.len()
            })
            .ok_or_else(|| bad("no end of central directory"))?;
        let end_at = len - tail_len + at as u64;
        let mut c = Cursor(&tail[at + 4..]);
        c.take(6)?;
        let count = c.u16()?;
        let (size32, start32) = (c.u32()?, c.u32()?);
        let (mut n, mut cd_size, mut cd_start) = (count.into(), size32.into(), start32.into());
        if count == SAT16 || size32 == SAT32 || start32 == SAT32 {
            let at = end_at
                .checked_sub(20)
                .ok_or_else(|| bad("no ZIP64 locator"))?;
            let locator = read_at(&mut r, at, 20, len)?;
            let mut c = Cursor(&locator);
            if c.u32()? != LOCATOR64 {
                return Err(bad("no ZIP64 locator"));
            }
            c.u32()?;
            let end64 = read_at(&mut r, c.u64()?, 56, len)?;
            let mut c = Cursor(&end64);
            if c.u32()? != END64 {
                return Err(bad("no ZIP64 end of central directory"));
            }
            c.take(28)?;
            n = c.u64()?;
            cd_size = c.u64()?;
            cd_start = c.u64()?;
        }
        let cd = read_at(&mut r, cd_start, cd_size, len)?;
        let mut c = Cursor(&cd);
        let mut entries = Vec::new();
        for _ in 0..n {
            if c.u32()? != CENTRAL {
                return Err(bad("bad central directory entry"));
            }
            c.take(4)?;
            let flags = c.u16()?;
            let method = c.u16()?;
            c.take(4)?;
            let crc = c.u32()?;
            let csize = c.u32()?;
            let size = c.u32()?;
            let (name_len, extra_len, comment_len) = (c.u16()?, c.u16()?, c.u16()?);
            c.take(8)?;
            let offset = c.u32()?;
            let name = c.take(name_len.into())?;
            let mut extra = Cursor(c.take(extra_len.into())?);
            c.take(comment_len.into())?;
            if flags & 1 != 0 {
                return Err(Error::NotImplemented("encrypted .npz entries"));
            }
            let mut e = Entry {
                name: String::from_utf8_lossy(name).into_owned(),
                method,
                crc,
                size: size.into(),
                csize: csize.into(),
                offset: offset.into(),
            };
            while extra.0.len() >= 4 {
                let (id, n) = (extra.u16()?, extra.u16()?);
                let mut field = Cursor(extra.take(n.into())?);
                if id == ZIP64_EXTRA {
                    for (v, raw) in [
                        (&mut e.size, size),
                        (&mut e.csize, csize),
                        (&mut e.offset, offset),
                    ] {
                        if raw == SAT32 {
                            *v = field.u64()?;
                        }
                    }
                }
            }
            entries.push(e);
        }
        Ok(NpzReader { r, len, entries })
    }

    /// The names of the arrays, without the `.npy` of their entries.
    pub fn names(&self) -> Vec<String> {
        self.entries
            .iter()
            .filter_map(|e| e.name.strip_suffix(".npy").map(str::to_string))
            .collect()
    }

    /// The names of all entries, those that are no `.npy` too.
    pub fn entry_names(&self) -> Vec<String> {
        self.entries.iter().map(|e| e.name.clone()).collect()
    }

    /// The array called `name`, with or without the `.npy` of its entry.
    pub fn get(&mut self, name: &str) -> Result<Array> {
        let file = format!("{name}.npy");
        let file = match self.entries.iter().any(|e| e.name == file) {
            true => &file,
            false => name,
        };
        let npy = self.bytes(file)?;
        read_npy(&mut npy.as_slice()).map_err(|err| npy_err(file, err))
    }

    /// What the entry `file` holds, unpacked.
    pub fn bytes(&mut self, file: &str) -> Result<Vec<u8>> {
        let e = self
            .entries
            .iter()
            .find(|e| e.name == file)
            .cloned()
            .ok_or_else(|| Error::Io(format!("{file} is not in the archive")))?;
        let local = read_at(&mut self.r, e.offset, 30, self.len)?;
        let mut c = Cursor(&local);
        if c.u32()? != LOCAL {
            return Err(bad("bad local header"));
        }
        c.take(22)?;
        let skip = u64::from(c.u16()?) + u64::from(c.u16()?);
        let data = read_at(&mut self.r, e.offset + 30 + skip, e.csize, self.len)?;
        let npy = match e.method {
            0 if e.csize == e.size => data,
            0 => return Err(bad("stored entry sizes differ")),
            8 => miniz_oxide::inflate::decompress_to_vec_with_limit(&data, e.size as usize)
                .map_err(|_| bad("corrupt deflate data or size past the recorded one"))?,
            _ => return Err(Error::NotImplemented("ZIP compression other than deflate")),
        };
        if npy.len() as u64 != e.size || crc32(&npy) != e.crc {
            return Err(bad(&format!("{} fails its CRC-32 check", e.name)));
        }
        Ok(npy)
    }
}

/// `numpy.load` of a `.npz`: every array with its name, in archive order.
pub fn load_npz(r: impl Read + Seek) -> Result<Vec<(String, Array)>> {
    let mut z = NpzReader::new(r)?;
    z.names()
        .into_iter()
        .map(|n| z.get(&n).map(|a| (n, a)))
        .collect()
}

/// The names of the arrays in a `.npz`, as `NpzFile.files` lists them.
pub fn list_npz(r: impl Read + Seek) -> Result<Vec<String>> {
    Ok(NpzReader::new(r)?.names())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DType, Order};
    use std::io::Cursor as Io;

    #[test]
    fn crc_of_check_string() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn round_trip_both_methods() {
        let a = Array::ones(DType::I32, &[3, 2], Order::F).unwrap();
        let b = Array::from_vec(vec![1.5f64, 2.5], &[2]).unwrap();
        for deflate in [false, true] {
            let mut buf = Vec::new();
            write_zip(&mut buf, &[("a", &a), ("b", &b)], deflate).unwrap();
            let got = load_npz(Io::new(&buf)).unwrap();
            assert_eq!(got[0].0, "a");
            assert!(got[0].1.is_f_contiguous());
            assert_eq!(got[1].1.to_vec::<f64>().unwrap(), vec![1.5, 2.5]);
        }
    }

    #[test]
    fn corruption_and_bombs_are_caught() {
        let a = Array::zeros(DType::F64, &[1000], Order::C).unwrap();
        let mut buf = Vec::new();
        savez_compressed(&mut buf, &[("a", &a)]).unwrap();
        // The central directory claims a smaller size than the data inflates to.
        let mut small = buf.clone();
        let cd = small
            .windows(4)
            .position(|w| w == CENTRAL.to_le_bytes())
            .unwrap();
        small[cd + 24..cd + 28].copy_from_slice(&100u32.to_le_bytes());
        assert!(NpzReader::new(Io::new(&small)).unwrap().get("a").is_err());
        // A flipped data byte.
        let mut flipped = buf.clone();
        flipped[40] ^= 0x55;
        assert!(NpzReader::new(Io::new(&flipped)).unwrap().get("a").is_err());
    }

    #[test]
    fn duplicate_names_are_refused() {
        let a = Array::zeros(DType::F64, &[1], Order::C).unwrap();
        assert!(savez(Vec::new(), &[("a", &a), ("a", &a)]).is_err());
    }
}
