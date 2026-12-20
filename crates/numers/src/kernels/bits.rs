//! Packing and unpacking bits, eight at a time and branch-free.

use crate::Array;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::kernels::element::RawBool;

/// The bytes of booleans.
pub(crate) fn bool_bytes(flags: &[RawBool]) -> &[u8] {
    // SAFETY: `RawBool` is a byte.
    unsafe { std::slice::from_raw_parts(flags.as_ptr().cast::<u8>(), flags.len()) }
}

/// A new `uint8` array of `out_shape`, whose rows along the last axis come from rows of `in_len`
/// elements of a C-contiguous source: `fill(range, part)` writes `part` in full from the source
/// elements in `range`, which run to the end of their row. Packing (`packs`) reads 8 elements for
/// each output byte, unpacking 1 for 8. Long rows are cut into pieces of whole bytes for threads.
pub(crate) fn rows(
    out_shape: &[usize],
    in_len: usize,
    packs: bool,
    fill: impl Fn(std::ops::Range<usize>, &mut [u8]) + Sync,
) -> Result<Array> {
    // SAFETY: every byte is written below.
    let mut out = unsafe { Array::alloc_k_order_uninit(DType::U8, out_shape, &[])? };
    let out_len = out_shape.last().copied().unwrap_or(1);
    let data = out.as_mut_slice::<u8>().ok_or(Error::InvalidValue)?;
    if data.is_empty() {
        return Ok(out);
    }
    // `at`, a multiple of 8, is where in its row a part of the output starts.
    let src_of = |row: usize, at: usize| {
        let skip = if packs { at * 8 } else { at / 8 };
        (row * in_len + skip.min(in_len))..(row + 1) * in_len
    };
    let rows = data.len() / out_len;
    if rows == 1 {
        let full = out_len / 8 * 8;
        let (head, tail) = data.split_at_mut(full);
        // Threads pay off from a few megabytes read and written: a unit is 8 output bytes and 64
        // or 1 source bytes.
        let grain = if packs { 1 << 15 } else { 1 << 18 };
        super::par::chunks(head, 8, grain, true, |first, part| {
            fill(src_of(0, first * 8), part)
        });
        fill(src_of(0, full), tail);
    } else {
        let grain = (1 << 17) / out_len + 1;
        super::par::chunks(data, out_len, grain, true, |first, part| {
            for (i, row) in part.chunks_mut(out_len).enumerate() {
                fill(src_of(first + i, 0), row);
            }
        });
    }
    Ok(out)
}

const ONES: u64 = 0x0101_0101_0101_0101;
const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;

/// The bit that each byte of a word keeps, first byte first: bit 0 first in little order, bit 7
/// first in big order. Multiplied with a word of 0s and 1s, the same constants gather those bits
/// into the top byte.
fn masks(big: bool) -> (u64, u64) {
    let (little, reversed) = (0x8040_2010_0804_0201, 0x0102_0408_1020_4080);
    if big {
        (reversed, little)
    } else {
        (little, reversed)
    }
}

/// Writes `dst` from the bits of `src`, eight bytes for each byte; zeros past its end.
pub(crate) fn unpack(src: &[u8], dst: &mut [u8], big: bool) {
    let (keep, _) = masks(big);
    super::walk::simd(
        #[inline(always)]
        || {
            let full = (dst.len() / 8).min(src.len());
            let (head, tail) = dst.split_at_mut(full * 8);
            for (out, &b) in head.chunks_exact_mut(8).zip(src) {
                let bits = (u64::from(b) * ONES) & keep;
                // Each byte is 0 or one bit, at most 0x80: adding 0x7f carries into its top bit.
                let word = ((bits + LOW) >> 7) & ONES;
                out.copy_from_slice(&word.to_le_bytes());
            }
            for (i, out) in tail.iter_mut().enumerate() {
                let at = full * 8 + i;
                *out = src
                    .get(at / 8)
                    .map_or(0, |&b| u8::from(b & (keep >> (8 * (at % 8))) as u8 != 0));
            }
        },
    )
}

/// Writes `dst` from eight bytes of `src` each, any byte but 0 a set bit; zeros past its end.
pub(crate) fn pack(src: &[u8], dst: &mut [u8], big: bool) {
    let (_, gather) = masks(big);
    let byte = move |x: u64| {
        // A 1 at the bottom of each byte that is not 0.
        let ones = ((((x & LOW) + LOW) | x) >> 7) & ONES;
        (ones.wrapping_mul(gather) >> 56) as u8
    };
    super::walk::simd(
        #[inline(always)]
        || {
            let full = (src.len() / 8).min(dst.len());
            let (head, tail) = dst.split_at_mut(full);
            for (out, chunk) in head.iter_mut().zip(src.chunks_exact(8)) {
                *out = byte(u64::from_le_bytes(chunk.try_into().expect("8 bytes")));
            }
            for (i, out) in tail.iter_mut().enumerate() {
                let from = ((full + i) * 8).min(src.len());
                let chunk = &src[from..(from + 8).min(src.len())];
                let mut word = [0u8; 8];
                word[..chunk.len()].copy_from_slice(chunk);
                *out = byte(u64::from_le_bytes(word));
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_bit_order() {
        for big in [false, true] {
            let src: Vec<u8> = (0..=255).collect();
            let mut bits = vec![9u8; 256 * 8 + 5];
            unpack(&src, &mut bits, big);
            for (i, &b) in bits.iter().enumerate() {
                let want = src.get(i / 8).map_or(0, |&x| {
                    if big {
                        (x >> (7 - i % 8)) & 1
                    } else {
                        (x >> (i % 8)) & 1
                    }
                });
                assert_eq!(b, want, "unpack {i} big={big}");
            }
            let mut back = vec![0u8; 257];
            let scaled: Vec<u8> = bits
                .iter()
                .map(|&b| b * (1 + (b as usize * 37 % 200) as u8))
                .collect();
            pack(&scaled, &mut back, big);
            assert_eq!(&back[..256], &src[..]);
            assert_eq!(back[256], 0);
        }
    }
}
