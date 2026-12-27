//! Views of a 2-d [`Array`] as a faer matrix, with no copy.

use faer::{MatMut, MatRef, c32, c64};

use crate::array::ArrayMut;
use crate::dtype::Item;
use crate::error::{Error, Result};
use crate::{Array, Complex};

/// An element type that faer has too: `f32`, `f64`, and `Complex<f32>` and `Complex<f64>`, which
/// are [`faer::c32`] and [`faer::c64`] there.
pub trait FaerItem: Item {
    /// The same type in faer.
    type Faer;
}

macro_rules! faer_item {
    ($($t:ty => $faer:ty),*) => {$(
        impl FaerItem for $t {
            type Faer = $faer;
        }
        // For the pointer cast in `parts`. Both complex types are `repr(C)` pairs `re, im`.
        const _: () = assert!(
            size_of::<$t>() == size_of::<$faer>() && align_of::<$t>() == align_of::<$faer>()
        );
    )*};
}
faer_item!(f32 => f32, f64 => f64, Complex<f32> => c32, Complex<f64> => c64);

/// Element `[0, 0]`, the numbers of rows and columns, and the steps between them in elements.
fn parts<T: FaerItem>(a: &Array) -> Result<(*mut T::Faer, usize, usize, isize, isize)> {
    if a.dtype() != T::DTYPE {
        return Err(Error::IncompatibleDType {
            expected: T::DTYPE,
            got: a.dtype(),
        });
    }
    let &[rows, cols] = a.shape() else {
        return Err(Error::value("a faer matrix needs a 2-d array"));
    };
    let strides = a.element_strides();
    // A step that is never taken can be anything, and in an empty array it need not stay inside
    // the memory or be a whole number of elements: 0 for those.
    let step = |len: usize, axis: usize| {
        if len > 1 && !a.is_empty() {
            strides[axis]
        } else {
            0
        }
    };
    Ok((a.as_ptr().cast(), rows, cols, step(rows, 0), step(cols, 1)))
}

impl Array {
    /// This 2-d array as a faer matrix of the same memory, whatever its strides. `T` is the
    /// dtype of the array; see [`FaerItem`]. Needs the `faer` feature, and faer 0.24.
    ///
    /// The matrix borrows the elements as [`Array::as_slice`] does.
    ///
    /// # Errors
    /// [`Error::IncompatibleDType`] if the dtype is not that of `T`, [`Error::Value`] if the array
    /// is not 2-d.
    ///
    /// ```
    /// use numers::Array;
    ///
    /// let a = Array::from_vec(vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
    /// let t = a.t();
    /// let m = t.as_faer::<f64>()?;
    /// assert_eq!((m.nrows(), m.ncols(), m[(2, 1)]), (3, 2, 6.0));
    /// # Ok::<(), numers::Error>(())
    /// ```
    ///
    /// No safe write can happen while the matrix is in use:
    ///
    /// ```compile_fail,E0502
    /// use numers::Array;
    ///
    /// let mut a = Array::from_vec(vec![1.0_f64; 4], &[2, 2])?;
    /// let m = a.as_faer::<f64>()?;
    /// a.writer()?;
    /// println!("{}", m[(0, 0)]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn as_faer<T: FaerItem>(&self) -> Result<MatRef<'_, T::Faer>> {
        let (ptr, rows, cols, row_step, col_step) = parts::<T>(self)?;
        // SAFETY: the dtype is `T`, whose layout is that of `T::Faer`. `Array::new` checked that
        // every element is initialized, aligned and inside the storage, which `self` keeps alive,
        // and that the strides are whole elements. Nothing writes the elements while `self` is
        // borrowed: safe writes need the only owner, and `writer_shared` forbids it.
        Ok(unsafe { MatRef::from_raw_parts(ptr, rows, cols, row_step, col_step) })
    }
}

impl<'a> ArrayMut<'a> {
    /// [`Array::as_faer`] to write through: a mutable faer matrix of the same memory.
    ///
    /// # Errors
    /// As [`Array::as_faer`]; also [`Error::ReadOnly`], and [`Error::Value`] if two elements
    /// share memory, as after [`Array::broadcast_to`]. Strides whose steps interleave are refused
    /// too, though no two elements may meet.
    ///
    /// ```
    /// use numers::{Array, DType, Order};
    ///
    /// let source = faer::Mat::from_fn(2, 3, |i, j| (i * 3 + j) as f64);
    /// let mut a = Array::zeros(DType::F64, &[2, 3], Order::C)?;
    /// a.writer()?.into_faer_mut::<f64>()?.copy_from(&source);
    /// assert_eq!(a.to_vec::<f64>(), Some(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]));
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn into_faer_mut<T: FaerItem>(self) -> Result<MatMut<'a, T::Faer>> {
        let a = self.get();
        let (ptr, rows, cols, row_step, col_step) = parts::<T>(a)?;
        if !a.is_writeable() {
            return Err(Error::ReadOnly);
        }
        // faer forbids two elements at one address. With two axes to step along, the longer step
        // must pass over the whole of the other axis.
        let (r, c) = (row_step.unsigned_abs(), col_step.unsigned_abs());
        let distinct = a.is_empty()
            || match (rows > 1, cols > 1) {
                (true, true) if r <= c => r > 0 && c >= r.saturating_mul(rows),
                (true, true) => c > 0 && r >= c.saturating_mul(cols),
                (true, false) => r > 0,
                (false, true) => c > 0,
                (false, false) => true,
            };
        if !distinct {
            return Err(Error::value("elements of the array share memory"));
        }
        // SAFETY: as in `as_faer`; the elements are writeable and at distinct addresses, and this
        // `ArrayMut`, used up here, is the only access to them for `'a`.
        Ok(unsafe { MatMut::from_raw_parts_mut(ptr, rows, cols, row_step, col_step) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DType, Order};

    /// Every element of the matrix is the array's element.
    fn same(a: &Array) {
        let m = a.as_faer::<f64>().unwrap();
        assert_eq!([m.nrows(), m.ncols()], a.shape());
        let want = a.to_vec::<f64>().unwrap();
        let got = (0..m.nrows()).flat_map(|i| (0..m.ncols()).map(move |j| m[(i, j)]));
        assert!(got.eq(want));
    }

    #[test]
    fn slices_of_complex_numbers_are_faers() {
        let a = [Complex::new(1.0f64, 2.0), Complex::new(3.0, 4.0)];
        let b: &[c64] = bytemuck::cast_slice(&a);
        assert_eq!(b, [c64::new(1.0, 2.0), c64::new(3.0, 4.0)]);
        let a = [Complex::new(1.0f32, 2.0)];
        assert_eq!(bytemuck::cast_slice::<_, c32>(&a), [c32::new(1.0, 2.0)]);
    }

    #[test]
    fn every_stride() {
        let a = Array::from_vec((0..24).map(f64::from).collect(), &[4, 6]).unwrap();
        same(&a);
        same(&a.t());
        let back = a.slice(0, 3, -1, 4).unwrap().slice(1, 5, -2, 3).unwrap();
        same(&back);
        same(&a.slice(0, 1, 1, 1).unwrap()); // one row
        same(&a.slice(1, 5, -1, 1).unwrap()); // one column
        let row = Array::from_vec(vec![1.0_f64, 2.0, 3.0], &[1, 3]).unwrap();
        same(&row.broadcast_to(&[4, 3]).unwrap()); // stride 0
        same(&a.slice(0, 0, 1, 0).unwrap());
        for shape in [[0, 0], [0, 3], [3, 0]] {
            same(&Array::zeros(DType::F64, &shape, Order::C).unwrap());
        }
        // Strides of an empty array are not checked.
        let odd = a.view(0, &[0, 3], &[isize::MAX, 3]).unwrap();
        same(&odd);
    }

    #[test]
    fn complex_without_a_copy() {
        let z = vec![Complex::new(1.0_f64, 2.0), Complex::new(3.0, 4.0)];
        let a = Array::from_vec(z, &[1, 2]).unwrap();
        let m = a.as_faer::<Complex<f64>>().unwrap();
        assert_eq!(m.as_ptr().cast::<u8>(), a.as_ptr().cast_const());
        assert_eq!(m[(0, 1)], c64::new(3.0, 4.0));
        let mut b = Array::from_vec(vec![Complex::new(0.0_f32, 0.0); 2], &[2, 1]).unwrap();
        let mut n = b.writer().unwrap().into_faer_mut::<Complex<f32>>().unwrap();
        n[(1, 0)] = c32::new(5.0, 6.0);
        assert_eq!(
            b.to_vec::<Complex<f32>>().unwrap()[1],
            Complex::new(5.0, 6.0)
        );
    }

    #[test]
    fn writes_reach_the_array() {
        let a = Array::from_vec(vec![0.0_f64; 12], &[3, 4]).unwrap();
        let back = a.t().slice(0, 3, -1, 4).unwrap();
        // SAFETY: no element is borrowed during the writes, on one thread.
        let writer = unsafe { back.writer_shared() };
        let mut m = writer.into_faer_mut::<f64>().unwrap();
        for i in 0..4 {
            for j in 0..3 {
                m[(i, j)] = (10 * i + j) as f64;
            }
        }
        assert_eq!(back.get_scalar(&[2, 1]).unwrap(), crate::Scalar::F64(21.0));
        assert_eq!(a.get_scalar(&[2, 3]).unwrap(), crate::Scalar::F64(2.0));
        same(&back);
        let mut empty = Array::zeros(DType::F64, &[0, 3], Order::C).unwrap();
        empty.writer().unwrap().into_faer_mut::<f64>().unwrap();
    }

    #[test]
    fn refused() {
        let mut a = Array::from_vec(vec![0.0_f64; 8], &[2, 4]).unwrap();
        assert!(matches!(
            a.as_faer::<f32>(),
            Err(Error::IncompatibleDType { .. })
        ));
        assert!(a.ravel(Order::C).unwrap().as_faer::<f64>().is_err());
        let size = 8;
        // Elements [0, 1] and [1, 0] are one; stride 0; one element over and over in a row.
        for (shape, strides) in [
            ([2, 2], [size, size]),
            ([2, 2], [0, size]),
            ([3, 1], [0, size]),
            ([1, 3], [size, 0]),
        ] {
            let v = a.view(0, &shape, &strides).unwrap();
            v.as_faer::<f64>().unwrap();
            // SAFETY: nothing is written.
            let writer = unsafe { v.writer_shared() };
            assert!(
                writer.into_faer_mut::<f64>().is_err(),
                "{shape:?} {strides:?}"
            );
        }
        a.set_read_only();
        let writer = a.writer().unwrap();
        assert_eq!(writer.into_faer_mut::<f64>().unwrap_err(), Error::ReadOnly);
    }
}
