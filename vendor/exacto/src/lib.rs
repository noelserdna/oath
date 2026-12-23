//! Integer-only TinyDecide kernels. This crate is the specification: the same code runs natively
//! (future inference node) and inside the Radix Engine, and must give bit-identical results.
//!
//! Rules: no floats, no platform-sized integers in arithmetic, explicit `wrapping_*`, little-endian
//! data, arithmetic shift right (floor) for every rescale, rounding constants folded into biases.
#![cfg_attr(not(test), no_std)]
extern crate alloc;

#[cfg(target_endian = "big")]
compile_error!("tinydecide-int reads little-endian data in place");

pub mod attn;
pub mod embed;
pub mod head; pub mod identity; // same line: panic locations in this file keep their line numbers (repro build)
pub mod nonlinear;
pub mod reference;
pub mod scalar;
pub mod state;
pub mod step;
pub mod swar;

/// Weights per scale block.
pub const BLOCK: usize = 32;

/// A q4 matrix plus its integer requantization data, borrowed from a canonical byte blob.
///
/// For token t and row r, with nibble value w = n - 8 and unsigned input q:
///   acc = sum_b m[r,b] * sum_{i in b} w[r,i] * (q[t,i] - zp[b])          (fits i32)
///   y   = clamp((acc * mult[r] + bias[r]) >> shift, BITS signed bits)
///
/// Layout: nibbles (rows*nb*16) | m i16 (rows*nb) | mult i32 (rows) | bias i64 (rows) | stat i64 (rows)
/// where stat[r] = sum_b m[r,b] * (OFFSET + zp[b] * sum_i w[r,i]) is precomputed for the packed kernels
/// (OFFSET depends on the input format, see [`Fmt`]). With 12-bit inputs acc is an i64 (|acc| < 2^40, so
/// |mult| must stay below 2^22).
#[derive(Clone, Copy)]
pub struct Mat<'a> {
    pub rows: usize,
    pub nb: usize,
    pub shift: u32,
    pub nib: &'a [u8],
    pub m: &'a [u8],
    pub mult: &'a [u8],
    pub bias: &'a [u8],
    pub stat: &'a [u8],
}

impl<'a> Mat<'a> {
    pub const fn byte_len(rows: usize, cols: usize) -> usize {
        let nb = cols / BLOCK;
        rows * nb * 16 + rows * nb * 2 + rows * (4 + 8 + 8)
    }

    pub fn parse(b: &'a [u8], rows: usize, cols: usize, shift: u32) -> Self {
        assert!(cols.is_multiple_of(BLOCK) && b.len() == Self::byte_len(rows, cols) && shift < 63);
        let nb = cols / BLOCK;
        let (nib, b) = b.split_at(rows * nb * 16);
        let (m, b) = b.split_at(rows * nb * 2);
        let (mult, b) = b.split_at(rows * 4);
        let (bias, stat) = b.split_at(rows * 8);
        Mat { rows, nb, shift, nib, m, mult, bias, stat }
    }

    pub fn cols(&self) -> usize {
        self.nb * BLOCK
    }

    /// The bounds every kernel relies on, for inputs of format F. Checked once, when the weights are
    /// accepted (their hash then binds them); the kernels themselves do not check.
    ///   |acc| <= sum_b |m_b| * 32 * 8 * QMAX, and |acc * mult| + |bias| < 2^62 (no wrap in requant);
    ///   8-bit inputs also keep each packed 32-bit lane below 2^31.
    pub fn validate<F: Fmt>(&self) -> bool {
        self.shift < 63
            && (0..self.rows).all(|r| {
                let sm: i128 = (0..self.nb).map(|b| (rd_i16(self.m, r * self.nb + b) as i128).abs()).sum();
                let acc = sm * (BLOCK as i128) * 8 * F::QMAX as i128;
                let (mult, bias) = ((rd_i32(self.mult, r) as i128).abs(), (rd_i64(self.bias, r) as i128).abs());
                (F::L != 4 || acc < 1 << 31) && acc * mult + bias < 1 << 62
            })
    }
}

/// Input number format of the q4 matrices: how many tokens share a u64 and how wide each input is.
pub trait Fmt {
    /// Tokens per packed word.
    const L: usize;
    /// Lane distance in bits.
    const LANE: u32;
    /// Largest input value.
    const QMAX: i64;
    /// Per-block lane offset contained in `stat`.
    const OFFSET: i64;
    /// Input width in bits, as written in parameter blob headers.
    const IN_BITS: u8;
    fn apply<const BITS: u32>(lut: &swar::Lut, mat: &Mat, out: &mut [i16]);
}
/// 8-bit inputs, 4 tokens per word.
pub struct Q8;
/// 12-bit inputs, 3 tokens per word.
pub struct Q12;

#[inline(always)]
pub fn rd_i16(b: &[u8], i: usize) -> i16 {
    debug_assert!(2 * i + 2 <= b.len()); // crate-internal callers only index inside parsed slices
    // SAFETY: callers index inside slices whose length was fixed by `parse`.
    unsafe { (b.as_ptr() as *const i16).add(i).read_unaligned() }
}
#[inline(always)]
pub fn rd_i32(b: &[u8], i: usize) -> i32 {
    debug_assert!(4 * i + 4 <= b.len());
    unsafe { (b.as_ptr() as *const i32).add(i).read_unaligned() }
}
#[inline(always)]
pub fn rd_i64(b: &[u8], i: usize) -> i64 {
    debug_assert!(8 * i + 8 <= b.len());
    unsafe { (b.as_ptr() as *const i64).add(i).read_unaligned() }
}

/// Saturate to a signed BITS-bit integer.
#[inline(always)]
pub fn sat<const BITS: u32>(v: i64) -> i16 {
    let hi = (1i64 << (BITS - 1)) - 1;
    let lo = -hi - 1;
    let v = if v > hi { hi } else { v };
    let v = if v < lo { lo } else { v };
    v as i16
}

#[inline(always)]
pub fn requant<const BITS: u32>(acc: i32, mult: i32, bias: i64, shift: u32) -> i16 {
    requant64::<BITS>(acc as i64, mult, bias, shift)
}
#[inline(always)]
pub fn requant64<const BITS: u32>(acc: i64, mult: i32, bias: i64, shift: u32) -> i16 {
    sat::<BITS>(acc.wrapping_mul(mult as i64).wrapping_add(bias) >> shift)
}
