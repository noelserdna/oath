//! Packed kernels: four tokens per u64.
//!
//! Inputs of 4 tokens are packed as X = q0 + q1<<16 + q2<<32 + q3<<48. Sums of w*X with signed w are
//! plain 64-bit integers whose four signed "lanes" are recovered by adding 0x8000 to each lane:
//!   16 terms: |lane| <= 16 * 8 * 255 = 32640 < 32768.
//! Widened lanes are multiplied by the signed block multiplier m; two 32-bit lanes per u64 again hold
//! signed values, recovered at the end: |acc| <= 8 blocks * 4095 * 65280 = 2138572800 < 2^31, and
//! 24 blocks * 1023 * 65280 = 1602754560 < 2^31. Hence |m| <= 4095 (nb <= 8) or <= 1023 (nb <= 24)
//! (more exactly: sum_b |m_b| * 65280 < 2^31). The offsets (2 * 0x8000 per block) are in `stat`.
use crate::*;
use alloc::vec::Vec;

const OFF: u64 = 0x8000_8000_8000_8000;
const LOW: u64 = 0x0000_FFFF_0000_FFFF;
pub const MAX_NB: usize = 24;

/// [t][cols] -> per group of F::L tokens, `cols` packed words.
pub fn pack<F: Fmt>(x: &[u16], cols: usize, t: usize) -> Vec<u64> {
    let g = t.div_ceil(F::L);
    let mut out = alloc::vec![0u64; g * cols];
    for k in 0..t {
        let (dst, sh) = (&mut out[(k / F::L) * cols..(k / F::L + 1) * cols], F::LANE * (k % F::L) as u32);
        for (d, &v) in dst.iter_mut().zip(&x[k * cols..(k + 1) * cols]) {
            *d |= (v as u64) << sh;
        }
    }
    out
}

/// Split two packed accumulators (tokens 0,2 and 1,3) and write four requantized outputs.
#[inline(always)]
unsafe fn finish<const BITS: u32>(mat: &Mat, r: usize, e: u64, o: u64, out: *mut i16) {
    let st = rd_i64(mat.stat, r) as u64;
    let st = st.wrapping_add(st << 32);
    let (e, o) = (e.wrapping_sub(st), o.wrapping_sub(st));
    let (mult, bias, sh) = (rd_i32(mat.mult, r), rd_i64(mat.bias, r), mat.shift);
    // the low lane is signed, so a negative low lane borrowed one from the high lane
    let hi = |v: u64| (v.wrapping_add(0x8000_0000) >> 32) as i32;
    let rows = mat.rows;
    *out.add(r) = requant::<BITS>(e as i32, mult, bias, sh);
    *out.add(rows + r) = requant::<BITS>(o as i32, mult, bias, sh);
    *out.add(2 * rows + r) = requant::<BITS>(hi(e), mult, bias, sh);
    *out.add(3 * rows + r) = requant::<BITS>(hi(o), mult, bias, sh);
}

/// Nibbles -> i8 weights in column order, for `matvec_swar`.
pub fn expand(mat: &Mat) -> Vec<i8> {
    let n = mat.rows * mat.nb;
    let mut w: Vec<i8> = Vec::with_capacity(n * 32);
    assert!(mat.nib.len() == n * 16);
    for b in 0..n {
        unsafe {
            let (p, q) = (mat.nib.as_ptr().add(b * 16), w.as_mut_ptr().add(b * 32));
            macro_rules! one { ($($i:literal)*) => { $(
                let v = *p.add($i) as i32;
                *q.add($i) = ((v & 15) - 8) as i8;
                *q.add($i + 16) = ((v >> 4) - 8) as i8;
            )* } }
            one!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
        }
    }
    unsafe { w.set_len(n * 32) };
    w
}

/// One group of 4 tokens with one 64-bit multiplication per weight.
pub fn matvec_swar<const BITS: u32>(mat: &Mat, w: &[i8], x4: &[u64], out: &mut [i16]) {
    assert!(w.len() == mat.rows * mat.cols() && x4.len() == mat.cols() && out.len() >= 4 * mat.rows);
    for r in 0..mat.rows {
        let (mut e, mut o) = (0u64, 0u64);
        for b in 0..mat.nb {
            unsafe {
                let p = w.as_ptr().add((r * mat.nb + b) * 32);
                let q = x4.as_ptr().add(b * 32);
                macro_rules! dot { ($($i:literal)*) => {
                    0u64 $( .wrapping_add((*p.add($i) as i64 as u64).wrapping_mul(*q.add($i))) )*
                } }
                let s = dot!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15).wrapping_add(OFF);
                let u = dot!(16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31).wrapping_add(OFF);
                let m = rd_i16(mat.m, r * mat.nb + b) as i64 as u64;
                e = e.wrapping_add((s & LOW).wrapping_add(u & LOW).wrapping_mul(m));
                o = o.wrapping_add(((s >> 16) & LOW).wrapping_add((u >> 16) & LOW).wrapping_mul(m));
            }
        }
        unsafe { finish::<BITS>(mat, r, e, o, out.as_mut_ptr()) };
    }
}

/// Lookup tables for one group of tokens (any format): for each weight byte position, the packed value of
/// (lo-8)*X[i] + (hi-8)*X[i+16] for all 256 byte values. Uses the model's own nibble bytes.
pub struct Lut(Vec<u64>);

impl Lut {
    pub fn new(max_cols: usize) -> Self {
        assert!(max_cols <= MAX_NB * BLOCK);
        Lut(alloc::vec![0u64; max_cols / BLOCK * 16 * 256])
    }

    pub fn build(&mut self, x4: &[u64]) {
        let nb = x4.len() / BLOCK;
        assert!(x4.len().is_multiple_of(BLOCK) && self.0.len() >= nb * 16 * 256);
        for b in 0..nb {
            for i in 0..16 {
                unsafe {
                    let lo = *x4.as_ptr().add(b * 32 + i);
                    let hi = *x4.as_ptr().add(b * 32 + i + 16);
                    let mut base = 0u64.wrapping_sub(lo.wrapping_add(hi) << 3);
                    let mut p = self.0.as_mut_ptr().add((b * 16 + i) * 256);
                    for _ in 0..8 {
                        macro_rules! run { ($off:literal : $($j:literal)*) => {
                            let mut v = base;
                            $( *p.add($off + $j) = v; v = v.wrapping_add(lo); )*
                            let _ = v;
                            base = base.wrapping_add(hi);
                        } }
                        run!(0: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
                        run!(16: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
                        p = p.add(32);
                    }
                }
            }
        }
    }

    /// Apply the current tables to every row: no multiplication per weight, one lookup per weight pair.
    fn apply8<const BITS: u32>(&self, mat: &Mat, out: &mut [i16]) {
        assert!(self.0.len() >= mat.nb * 16 * 256 && out.len() >= 4 * mat.rows && mat.nb.is_multiple_of(8));
        assert!(mat.nib.len() == mat.rows * mat.nb * 16 && mat.m.len() == mat.rows * mat.nb * 2);
        let mut p = mat.nib.as_ptr();
        let mut mp = mat.m.as_ptr() as *const i16;
        for r in 0..mat.rows {
            let (mut e, mut o) = (0u64, 0u64);
            let mut t = self.0.as_ptr();
            for _ in 0..mat.nb / 8 {
                unsafe {
                    macro_rules! look { ($b:literal: $($i:literal)*) => {
                        0u64 $( .wrapping_add(*t.add(($b * 16 + $i) * 256 + *p.add($b * 16 + $i) as usize)) )*
                    } }
                    macro_rules! blk { ($($b:literal)*) => { $(
                        let s = look!($b: 0 1 2 3 4 5 6 7).wrapping_add(OFF);
                        let u = look!($b: 8 9 10 11 12 13 14 15).wrapping_add(OFF);
                        let m = mp.add($b).read_unaligned() as i64 as u64;
                        e = e.wrapping_add((s & LOW).wrapping_add(u & LOW).wrapping_mul(m));
                        o = o.wrapping_add(((s >> 16) & LOW).wrapping_add((u >> 16) & LOW).wrapping_mul(m));
                    )* } }
                    blk!(0 1 2 3 4 5 6 7);
                    p = p.add(128);
                    mp = mp.add(8);
                    t = t.add(8 * 16 * 256);
                }
            }
            unsafe { finish::<BITS>(mat, r, e, o, out.as_mut_ptr()) };
        }
    }

    /// 12-bit version: three 21-bit lanes. 32 terms: |lane| <= 32 * 8 * 4095 = 1048320 < 2^20, so a whole
    /// block is summed before splitting; each lane then has its own 64-bit accumulator.
    fn apply12<const BITS: u32>(&self, mat: &Mat, out: &mut [i16]) {
        const OFF21: u64 = (1 << 20) | (1 << 41) | (1 << 62);
        const M21: u64 = (1 << 21) - 1;
        let rows = mat.rows;
        assert!(self.0.len() >= mat.nb * 16 * 256 && out.len() >= 3 * rows && mat.nb.is_multiple_of(8));
        assert!(mat.nib.len() == rows * mat.nb * 16 && mat.m.len() == rows * mat.nb * 2);
        let mut p = mat.nib.as_ptr();
        let mut mp = mat.m.as_ptr() as *const i16;
        for r in 0..rows {
            let (mut a, mut c, mut d) = (0i64, 0i64, 0i64);
            let mut t = self.0.as_ptr();
            for _ in 0..mat.nb / 8 {
                unsafe {
                    macro_rules! look { ($b:literal: $($i:literal)*) => {
                        0u64 $( .wrapping_add(*t.add(($b * 16 + $i) * 256 + *p.add($b * 16 + $i) as usize)) )*
                    } }
                    macro_rules! blk { ($($b:literal)*) => { $(
                        let s = look!($b: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15).wrapping_add(OFF21);
                        let m = mp.add($b).read_unaligned() as i64;
                        a = a.wrapping_add(((s & M21) as i64).wrapping_mul(m));
                        c = c.wrapping_add((((s >> 21) & M21) as i64).wrapping_mul(m));
                        d = d.wrapping_add(((s >> 42) as i64).wrapping_mul(m));
                    )* } }
                    blk!(0 1 2 3 4 5 6 7);
                    p = p.add(128);
                    mp = mp.add(8);
                    t = t.add(8 * 16 * 256);
                }
            }
            let (st, mult, bias) = (rd_i64(mat.stat, r), rd_i32(mat.mult, r), rd_i64(mat.bias, r));
            unsafe {
                let o = out.as_mut_ptr().add(r);
                *o = requant64::<BITS>(a.wrapping_sub(st), mult, bias, mat.shift);
                *o.add(rows) = requant64::<BITS>(c.wrapping_sub(st), mult, bias, mat.shift);
                *o.add(2 * rows) = requant64::<BITS>(d.wrapping_sub(st), mult, bias, mat.shift);
            }
        }
    }
}

impl Fmt for Q8 {
    const L: usize = 4;
    const LANE: u32 = 16;
    const QMAX: i64 = 255;
    const OFFSET: i64 = 1 << 16;
    const IN_BITS: u8 = 8;
    #[inline(always)]
    fn apply<const BITS: u32>(lut: &Lut, mat: &Mat, out: &mut [i16]) {
        lut.apply8::<BITS>(mat, out)
    }
}
impl Fmt for Q12 {
    const L: usize = 3;
    const LANE: u32 = 21;
    const QMAX: i64 = 4095;
    const OFFSET: i64 = 1 << 20;
    const IN_BITS: u8 = 12;
    #[inline(always)]
    fn apply<const BITS: u32>(lut: &Lut, mat: &Mat, out: &mut [i16]) {
        lut.apply12::<BITS>(mat, out)
    }
}
