//! Arrays on memory-mapped files: `numpy.memmap` and `numpy.lib.format.open_memmap`.

use std::fs::File;
use std::io::{Seek, Write};
use std::sync::Arc;

use memmap2::MmapOptions;

use crate::array::Array;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::io::{NpyError, npy_header, read_header};
use crate::io_binary::io_err;
use crate::layout::{Order, checked_count, contiguous_strides};
use crate::storage::{MapAccess, Storage};

/// How a file is opened and mapped: NumPy's `mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapMode {
    /// `r`: an existing file, read-only.
    Read,
    /// `r+`: an existing file, for reading and writing.
    ReadWrite,
    /// `w+`: a new or overwritten file, for reading and writing.
    Create,
    /// `c`: an existing file; changes stay in memory.
    CopyOnWrite,
}

impl MapMode {
    /// The mode NumPy calls `name`.
    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "r" | "readonly" => MapMode::Read,
            "r+" | "readwrite" => MapMode::ReadWrite,
            "w+" | "write" => MapMode::Create,
            "c" | "copyonwrite" => MapMode::CopyOnWrite,
            _ => {
                return Err(Error::value(format!(
                    "mode must be one of ['r', 'c', 'r+', 'w+', 'readonly', 'copyonwrite', \
                     'readwrite', 'write'] (got '{name}')"
                )));
            }
        })
    }

    /// NumPy's short name.
    pub fn name(self) -> &'static str {
        match self {
            MapMode::Read => "r",
            MapMode::ReadWrite => "r+",
            MapMode::Create => "w+",
            MapMode::CopyOnWrite => "c",
        }
    }

    /// The mode an array has whose file was just made: it is not to be emptied again.
    pub fn reopened(self) -> Self {
        match self {
            MapMode::Create => MapMode::ReadWrite,
            m => m,
        }
    }

    /// The mode to open the file with, as C and Python spell it.
    pub fn open_mode(self) -> &'static str {
        match self {
            MapMode::Read | MapMode::CopyOnWrite => "rb",
            MapMode::ReadWrite => "r+b",
            MapMode::Create => "w+b",
        }
    }
}

/// The bytes of an array of `shape` at `offset` and where they end, or why none can be there
/// whatever the file holds. Opening a file for `w+` empties it, so a caller asks this first.
pub fn check_extent(dtype: DType, offset: u64, shape: &[usize]) -> Result<(usize, u64)> {
    check_offset(dtype, offset)?;
    let too_big = || Error::value("array is too big");
    let bytes = checked_count(shape)
        .and_then(|n| n.checked_mul(dtype.size()))
        .filter(|&b| isize::try_from(b).is_ok())
        .ok_or_else(too_big)?;
    let end = offset.checked_add(bytes as u64).ok_or_else(too_big)?;
    Ok((bytes, end))
}

fn check_offset(dtype: DType, offset: u64) -> Result<()> {
    if !offset.is_multiple_of(dtype.align().max(1) as u64) {
        return Err(Error::NotImplemented(
            "memmap from an offset that is not aligned for the dtype",
        ));
    }
    Ok(())
}

/// An array on the bytes of `file` from byte `offset`: as many elements as the file holds, or
/// `shape` in `order`. The modes that write make a shorter file longer.
///
/// # Safety
/// While the array or a view of it lives, nothing may shrink the file, and other processes may not
/// write what this one reads, as for any shared memory. Nor may another mapping of the same bytes in
/// this process write them while elements are borrowed: each array counts only its own views.
pub unsafe fn map_file(
    file: &File,
    dtype: DType,
    mode: MapMode,
    offset: u64,
    shape: Option<&[usize]>,
    order: Order,
) -> Result<Array> {
    if dtype.is_vstring() {
        return Err(Error::value(
            "Array can't be memory-mapped: Python objects in dtype.",
        ));
    }
    let size = dtype.size() as u64;
    check_offset(dtype, offset)?;
    let mut on_disk = file.metadata().map_err(io_err)?.len();
    let rest;
    let shape = match shape {
        Some(s) => s,
        None if mode == MapMode::Create => {
            return Err(Error::value("shape must be given if mode == 'w+'"));
        }
        None => {
            let bytes = on_disk.checked_sub(offset);
            let Some(bytes) = bytes.filter(|b| size > 0 && b.is_multiple_of(size)) else {
                return Err(Error::value(
                    "Size of available data is not a multiple of the data-type size.",
                ));
            };
            rest = [(bytes / size) as usize];
            &rest
        }
    };
    let (bytes, end) = check_extent(dtype, offset, shape)?;
    if matches!(mode, MapMode::ReadWrite | MapMode::Create) && on_disk < end.max(1) {
        on_disk = end.max(1);
        file.set_len(on_disk).map_err(io_err)?;
    }
    if on_disk == 0 {
        return Err(Error::value("cannot mmap an empty file"));
    }
    if on_disk < end {
        return Err(Error::value("mmap length is greater than file size"));
    }
    let mut options = MmapOptions::new();
    // A map holds at least a byte. An empty array never touches it, so it maps the first one of the
    // file: Windows refuses a map past the end, where `offset` may be.
    let (at, len) = if bytes == 0 { (0, 1) } else { (offset, bytes) };
    options.offset(at).len(len);
    let (map, access) = match mode {
        MapMode::Read => (options.map_raw_read_only(file), MapAccess::ReadOnly),
        MapMode::ReadWrite | MapMode::Create => (options.map_raw(file), MapAccess::Shared),
        // SAFETY: the caller keeps the file as it is.
        MapMode::CopyOnWrite => (
            unsafe { options.map_copy(file) }.map(Into::into),
            MapAccess::Private,
        ),
    };
    // SAFETY: mapped just now with this access; the caller keeps the file from shrinking.
    let storage = unsafe { Storage::mapped(map.map_err(io_err)?, access) };
    let strides = contiguous_strides(shape, dtype.size(), order)?;
    let writeable = mode != MapMode::Read;
    Array::new(Arc::new(storage), 0, dtype, shape, &strides, writeable)
}

/// The array in the `.npy` file `file`, memory-mapped, and the offset of its elements.
///
/// # Safety
/// As for [`map_file`].
pub unsafe fn map_npy(file: &mut File, mode: MapMode) -> Result<(Array, u64)> {
    let header = read_header(file).map_err(|e| match e {
        NpyError::Array(e) => e,
        e => Error::value(e.to_string()),
    })?;
    let offset = file.stream_position().map_err(io_err)?;
    let dtype = header.dtype;
    let order = if header.fortran { Order::F } else { Order::C };
    // SAFETY: passed on to the caller.
    let a = unsafe { map_file(file, dtype, mode, offset, Some(&header.shape), order) }?;
    Ok((a, offset))
}

/// A new `.npy` file that is yet to be written.
#[derive(Clone, Debug)]
pub struct NewNpy {
    header: Vec<u8>,
    dtype: DType,
    shape: Vec<usize>,
    order: Order,
}

impl NewNpy {
    /// Checks all of a new file's description, before the file is opened and so emptied. The dtype
    /// is `float64` if none is given.
    pub fn new(
        dtype: Option<DType>,
        shape: Vec<usize>,
        fortran: bool,
        version: Option<(u8, u8)>,
    ) -> Result<Self> {
        let dtype = dtype.unwrap_or(DType::F64);
        if let Some((major, minor)) = version.filter(|v| ![(1, 0), (2, 0), (3, 0)].contains(v)) {
            return Err(Error::value(format!(
                "we only support format version (1,0), (2,0), and (3,0), not ({major}, {minor})"
            )));
        }
        let header =
            npy_header(dtype, fortran, &shape, version).map_err(|e| Error::value(e.to_string()))?;
        check_extent(dtype, header.len() as u64, &shape)?;
        let order = if fortran { Order::F } else { Order::C };
        Ok(NewNpy {
            header,
            dtype,
            shape,
            order,
        })
    }
}

/// Writes the header of `new` to `file` and maps zeros behind it; also gives the offset of the
/// elements.
///
/// # Safety
/// As for [`map_file`].
pub unsafe fn create_npy(file: &mut File, new: &NewNpy) -> Result<(Array, u64)> {
    file.write_all(&new.header).map_err(io_err)?;
    let offset = new.header.len() as u64;
    let shape = Some(&new.shape[..]);
    let mode = MapMode::ReadWrite;
    // SAFETY: passed on to the caller.
    let a = unsafe { map_file(file, new.dtype, mode, offset, shape, new.order) }?;
    Ok((a, offset))
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::Scalar;

    fn scratch(name: &str) -> (std::path::PathBuf, File) {
        let path = std::env::temp_dir().join(format!("numers-{}-{name}", std::process::id()));
        let file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        (path, file)
    }

    #[test]
    fn writes_reach_the_file_unless_private_or_read_only() {
        let (path, file) = scratch("modes");
        let map = |mode, offset, shape: Option<&[usize]>| {
            // SAFETY: only this test uses the file, and nothing shrinks it.
            unsafe { map_file(&file, DType::I32, mode, offset, shape, Order::C) }
        };
        let a = map(MapMode::Create, 8, Some(&[2, 3])).unwrap();
        assert_eq!(file.metadata().unwrap().len(), 32);
        assert!(a.storage().is_mapped());
        let row = a.slice(0, 1, 1, 1).unwrap();
        row.write_scalar(&[0, 2], Scalar::I32(7)).unwrap();
        a.storage().flush().unwrap();

        let c = map(MapMode::CopyOnWrite, 8, Some(&[6])).unwrap();
        assert_eq!(c.get_scalar(&[5]).unwrap(), Scalar::I32(7));
        c.write_scalar(&[0], Scalar::I32(-1)).unwrap();
        let r = map(MapMode::Read, 0, None).unwrap();
        assert_eq!(r.to_vec::<i32>().unwrap(), [0, 0, 0, 0, 0, 0, 0, 7]);
        assert_eq!(r.write_scalar(&[0], Scalar::I32(1)), Err(Error::ReadOnly));
        // No array on a read-only map may claim to be writeable.
        let s = r.storage().clone();
        assert_eq!(
            Array::new(s, 0, DType::I32, &[8], &[4], true).unwrap_err(),
            Error::ReadOnly
        );
        assert!(map(MapMode::Read, 0, Some(&[9])).is_err());
        assert!(matches!(
            map(MapMode::Read, 2, Some(&[1])),
            Err(Error::NotImplemented(_))
        ));
        assert!(map(MapMode::Read, 32, Some(&[0, 4])).unwrap().is_empty());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn npy_files_round_trip() {
        let (path, mut file) = scratch("npy");
        assert!(NewNpy::new(None, vec![2], false, Some((4, 0))).is_err());
        assert!(check_extent(DType::I32, 2, &[2]).is_err());
        let new = NewNpy::new(None, vec![2, 3], true, None).unwrap();
        // SAFETY: as above.
        let (mut a, offset) = unsafe { create_npy(&mut file, &new) }.unwrap();
        assert!(a.is_f_contiguous() && offset == 128);
        a.set_scalar(&[1, 2], Scalar::F64(2.5)).unwrap();
        file.rewind().unwrap();
        // SAFETY: as above.
        let (b, _) = unsafe { map_npy(&mut file, MapMode::Read) }.unwrap();
        assert_eq!(b.get_scalar(&[1, 2]).unwrap(), Scalar::F64(2.5));
        let read = crate::read_npy(&mut File::open(&path).unwrap()).unwrap();
        assert_eq!(read.to_vec::<f64>(), b.to_vec::<f64>());
        std::fs::remove_file(path).unwrap();
    }
}
