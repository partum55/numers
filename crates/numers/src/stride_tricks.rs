//! Views made from a shape and strides (`numpy.lib.stride_tricks`) and the bytes an array spans.

#![forbid(unsafe_code)]

use crate::{Array, Error, Order, Result, contiguous_strides, resolve_axis};

/// A view of `a`'s memory with another shape and strides in bytes (`as_strided`); without strides
/// those of `a`, or C order if `a` is contiguous. Unlike NumPy, a view that would leave the memory
/// `a` lies in is always an error.
///
/// ```
/// use numers::Array;
/// use numers::stride_tricks::as_strided;
///
/// let a = Array::from_vec(vec![1i64, 2, 3, 4], &[4])?;
/// let v = as_strided(&a, Some(&[3, 2]), Some(&[8, 8]))?;
/// assert_eq!(v.to_vec::<i64>().unwrap(), [1, 2, 2, 3, 3, 4]);
/// assert!(as_strided(&a, Some(&[5]), None).is_err());
/// # Ok::<(), numers::Error>(())
/// ```
pub fn as_strided(a: &Array, shape: Option<&[usize]>, strides: Option<&[isize]>) -> Result<Array> {
    let shape = shape.unwrap_or(a.shape());
    let own;
    let strides = match strides {
        Some(s) => s,
        None if a.is_c_contiguous() => {
            own = contiguous_strides(shape, a.itemsize(), Order::C)?;
            &own
        }
        None => a.strides(),
    };
    if strides.len() != shape.len() {
        return Err(Error::Value(
            "mismatch in length of strides and shape".into(),
        ));
    }
    if shape.contains(&0) {
        return Array::empty(a.dtype(), shape, Order::C);
    }
    a.view(0, shape, strides).map_err(|e| match e {
        Error::TooManyDims(_) => e,
        _ => Error::Value(
            "Given shape and strides would access memory out of bounds or not aligned to the elements"
                .into(),
        ),
    })
}

/// Every window of `window` elements along `axes` (all axes without them), the windows on new last
/// axes: `sliding_window_view`. An axis may be given more than once.
///
/// ```
/// use numers::Array;
/// use numers::stride_tricks::sliding_window_view;
///
/// let a = Array::from_vec(vec![1i64, 2, 3, 4], &[4])?;
/// let v = sliding_window_view(&a, &[3], None)?;
/// assert_eq!(v.shape(), [2, 3]);
/// assert_eq!(v.to_vec::<i64>().unwrap(), [1, 2, 3, 2, 3, 4]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn sliding_window_view(a: &Array, window: &[isize], axes: Option<&[isize]>) -> Result<Array> {
    let value = |m: String| Err(Error::Value(m));
    let sizes: std::result::Result<Vec<usize>, _> =
        window.iter().map(|&n| usize::try_from(n)).collect();
    let Ok(sizes) = sizes else {
        return value("`window_shape` cannot contain negative values".into());
    };
    let axes: Vec<usize> = match axes {
        None if sizes.len() != a.ndim() => {
            return value(format!(
                "Since axis is `None`, must provide window_shape for all dimensions of `x`; got {} \
                 window_shape elements and `x.ndim` is {}.",
                sizes.len(),
                a.ndim()
            ));
        }
        None => (0..a.ndim()).collect(),
        Some(axes) => axes
            .iter()
            .map(|&ax| resolve_axis(ax, a.ndim()))
            .collect::<Result<_>>()?,
    };
    if sizes.len() != axes.len() {
        return value(format!(
            "Must provide matching length window_shape and axis; got {} window_shape elements and {} \
             axes elements.",
            sizes.len(),
            axes.len()
        ));
    }
    let (mut shape, mut strides) = (a.shape().to_vec(), a.strides().to_vec());
    for (&ax, &n) in axes.iter().zip(&sizes) {
        if shape[ax] < n {
            return value("window shape cannot be larger than input array shape".into());
        }
        // A window of 0 fits once more than there are elements.
        shape[ax] = shape[ax] + 1 - n;
        strides.push(a.strides()[ax]);
    }
    shape.extend(&sizes);
    as_strided(a, Some(&shape), Some(&strides))
}

/// The addresses of the first byte of `a` and of the one past its last (`byte_bounds`).
///
/// ```
/// let a = numers::Array::from_vec(vec![1i32, 2, 3], &[3]).unwrap();
/// let (low, high) = numers::stride_tricks::byte_bounds(&a);
/// assert_eq!(high - low, 12);
/// ```
pub fn byte_bounds(a: &Array) -> (usize, usize) {
    let start = a.as_ptr().addr();
    if a.is_c_contiguous() {
        return (start, start + a.nbytes());
    }
    let (mut low, mut high) = (start, start);
    for (&n, &s) in a.shape().iter().zip(a.strides()) {
        let span = (n as isize - 1) * s;
        if span < 0 {
            low = low.wrapping_add_signed(span);
        } else {
            high = high.wrapping_add_signed(span);
        }
    }
    (low, high + a.itemsize())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_along_axes() {
        let a = Array::from_vec((0..12i64).collect(), &[3, 4]).unwrap();
        let v = sliding_window_view(&a, &[2, 2], None).unwrap();
        assert_eq!(v.shape(), [2, 3, 2, 2]);
        assert_eq!(v.to_vec::<i64>().unwrap()[..4], [0, 1, 4, 5]);
        let v = sliding_window_view(&a, &[2, 2], Some(&[1, -1])).unwrap();
        assert_eq!(v.shape(), [3, 2, 2, 2]);
        assert_eq!(v.to_vec::<i64>().unwrap()[..4], [0, 1, 1, 2]);
        for (window, axes) in [
            (&[-1isize, 1][..], None),
            (&[1], None),
            (&[1], Some(&[0isize, 1][..])),
            (&[5], Some(&[1])),
            (&[1], Some(&[2])),
        ] {
            assert!(sliding_window_view(&a, window, axes).is_err());
        }
    }

    #[test]
    fn strides_stay_in_memory() {
        let a = Array::from_vec((0..6i64).collect(), &[6]).unwrap();
        let back = a.slice(0, 5, -1, 6).unwrap();
        assert_eq!(byte_bounds(&back), byte_bounds(&a));
        assert!(as_strided(&back, Some(&[7]), Some(&[-8])).is_err());
        assert!(as_strided(&a, Some(&[2]), Some(&[4, 4])).is_err());
        let same = as_strided(&a, Some(&[4]), Some(&[0])).unwrap();
        assert_eq!(same.to_vec::<i64>().unwrap(), [0; 4]);
        assert_eq!(as_strided(&a, Some(&[0, 9]), None).unwrap().shape(), [0, 9]);
    }
}
