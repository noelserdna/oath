//! Naive reference kernels: the readable definition every fast kernel is compared against.
use crate::*;

pub fn weight(mat: &Mat, r: usize, c: usize) -> i64 {
    let (b, i) = (c / BLOCK, c % BLOCK);
    let byte = mat.nib[(r * mat.nb + b) * 16 + (i & 15)];
    (if i < 16 { byte & 15 } else { byte >> 4 }) as i64 - 8
}

/// x: [t][cols] unsigned inputs; zp: one zero point per block; out: [t][rows].
/// Computed in i128 with its own requantization, so it shares no wrapping arithmetic with the kernels.
pub fn matvec_ref<const BITS: u32>(mat: &Mat, zp: &[i32], x: &[u16], t: usize, out: &mut [i16]) {
    let cols = mat.cols();
    for k in 0..t {
        for r in 0..mat.rows {
            let mut acc = 0i128;
            for c in 0..cols {
                let b = c / BLOCK;
                let m = rd_i16(mat.m, r * mat.nb + b) as i128;
                acc += m * weight(mat, r, c) as i128 * (x[k * cols + c] as i128 - zp[b] as i128);
            }
            let y = (acc * rd_i32(mat.mult, r) as i128 + rd_i64(mat.bias, r) as i128) >> mat.shift;
            let hi = (1i128 << (BITS - 1)) - 1;
            out[k * mat.rows + r] = y.clamp(-hi - 1, hi) as i16;
        }
    }
}

/// The precomputed per-row constant used by the packed kernels.
pub fn stat<F: Fmt>(mat: &Mat, zp: &[i32], r: usize) -> i64 {
    (0..mat.nb)
        .map(|b| {
            let sw: i64 = (0..BLOCK).map(|i| weight(mat, r, b * BLOCK + i)).sum();
            rd_i16(mat.m, r * mat.nb + b) as i64 * (F::OFFSET + zp[b] as i64 * sw)
        })
        .sum()
}
